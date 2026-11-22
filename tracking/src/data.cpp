/**
 * @file data.cpp
 * @author jinghao
 * @brief the realization of data process
 * @date 2026-11-21
 * @copyright Copyright (c) 2026
 *
 */
#include "tracking/core.hpp"

#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace tracking {
namespace {
std::vector<std::string> split(const std::string &line, char delimiter) {
  std::vector<std::string> result;
  std::istringstream stream(line);
  std::string item;
  while (std::getline(stream, item, delimiter))
    result.push_back(item);
  return result;
}
std::string filename(int index, const char *suffix) {
  std::ostringstream out;
  out << std::setw(5) << std::setfill('0') << index << suffix;
  return out.str();
}
Pose read_pose(const YAML::Node &node) {
  if (!node.IsSequence() || node.size() != 4)
    throw std::invalid_argument("extrinsic must be 4x4");
  Eigen::Matrix4d matrix;
  for (int row = 0; row < 4; ++row) {
    if (!node[row].IsSequence() || node[row].size() != 4)
      throw std::invalid_argument("extrinsic must be 4x4");
    for (int col = 0; col < 4; ++col)
      matrix(row, col) = node[row][col].as<double>();
  }
  const Eigen::Matrix3d R = matrix.topLeftCorner<3, 3>();
  if (!matrix.allFinite() ||
      !matrix.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-10) ||
      !(R.transpose() * R).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      std::abs(R.determinant() - 1.) > 1e-6)
    throw std::invalid_argument("invalid rigid extrinsic");
  return Pose(matrix);
}
std::int64_t integer(const std::string &value) {
  std::size_t used = 0;
  const auto result = std::stoll(value, &used);
  if (used != value.size())
    throw std::invalid_argument("noninteger pair table value");
  return result;
}
} // namespace

Dataset load_dataset(const std::filesystem::path &directory, std::size_t end) {
  Dataset result;
  result.directory = std::filesystem::absolute(directory);
  const auto metadata =
      YAML::LoadFile((result.directory / "meta/calib.yaml").string());
  auto &c = result.calibration;
  const auto camera = metadata["left_camera"];
  c.width = camera["width"].as<int>();
  c.height = camera["height"].as<int>();
  if (c.width <= 0 || c.height <= 0)
    throw std::invalid_argument("invalid image dimensions");
  c.image_height = static_cast<int>(
      std::lround(static_cast<double>(c.height) * c.image_width / c.width));
  if (c.image_height < 1)
    throw std::invalid_argument("invalid resized image height");
  const auto K = camera["K"];
  if (!K.IsSequence() || K.size() != 3)
    throw std::invalid_argument("K must be 3x3");
  for (int row = 0; row < 3; ++row) {
    if (!K[row].IsSequence() || K[row].size() != 3)
      throw std::invalid_argument("K must be 3x3");
    for (int col = 0; col < 3; ++col)
      c.K(row, col) = K[row][col].as<double>();
  }
  if (!c.K.allFinite() || c.K(0, 0) <= 0 || c.K(1, 1) <= 0 ||
      !c.K.row(2).isApprox(Eigen::RowVector3d(0, 0, 1), 1e-12))
    throw std::invalid_argument("invalid camera K");
  if (!camera["D"].IsSequence())
    throw std::invalid_argument("rectified camera distortion is required");
  for (const auto &distortion : camera["D"])
    if (std::abs(distortion.as<double>()) > 1e-12)
      throw std::invalid_argument("tracking requires rectified images");
  const double sx = static_cast<double>(c.image_width) / c.width,
               sy = static_cast<double>(c.image_height) / c.height;
  c.K.row(0) *= sx;
  c.K.row(1) *= sy;
  c.K(0, 2) += .5 * sx - .5;
  c.K(1, 2) += .5 * sy - .5;
  c.body_camera = read_pose(metadata["camera_to_body"]["T_body_cam"]);
  c.body_lidar = read_pose(metadata["lidar_to_body"]["T_body_lidar"]);
  c.origin_us = metadata["time"]["origin_utc_us"].as<std::int64_t>();
  if (metadata["pcd_indexing"] &&
      metadata["pcd_indexing"].as<std::string>() != "output_index")
    throw std::invalid_argument("PCD files must use output_index");
  std::ifstream stream(result.directory / "meta/pairs.csv");
  if (!stream)
    throw std::runtime_error("cannot open pairs.csv");
  std::string line;
  std::getline(stream, line);
  const auto header = split(line, ',');
  std::map<std::string, std::size_t> columns;
  for (std::size_t i = 0; i < header.size(); ++i)
    if (!columns.emplace(header[i], i).second)
      throw std::invalid_argument("duplicate pair column");
  for (const char *name :
       {"output_index", "camera_index", "lidar_index", "camera_utc_us",
        "lidar_utc_us", "lidar_minus_camera_us"})
    if (!columns.count(name))
      throw std::invalid_argument(std::string("missing pair column: ") + name);
  std::vector<Pair> pairs;
  std::set<std::int64_t> cameras, scans;
  while (std::getline(stream, line)) {
    if (line.empty())
      continue;
    const auto fields = split(line, ',');
    if (fields.size() != header.size())
      throw std::invalid_argument("incomplete pair row");
    const auto get = [&](const char *name) {
      return integer(fields.at(columns.at(name)));
    };
    const auto index = get("output_index"), camera_index = get("camera_index"),
               scan_index = get("lidar_index");
    if (index != static_cast<std::int64_t>(pairs.size()) || camera_index < 0 ||
        scan_index < 0 || !cameras.insert(camera_index).second ||
        !scans.insert(scan_index).second)
      throw std::invalid_argument("pair indices must be consecutive/unique");
    Pair pair{static_cast<int>(index), get("camera_utc_us"),
              get("lidar_utc_us")};
    if (pair.lidar_us - pair.camera_us != get("lidar_minus_camera_us") ||
        std::llabs(pair.lidar_us - pair.camera_us) > 250000)
      throw std::invalid_argument("invalid scan-camera time difference");
    if (!pairs.empty() && (pair.camera_us <= pairs.back().camera_us ||
                           pair.lidar_us <= pairs.back().lidar_us))
      throw std::invalid_argument("sensor times must be strictly increasing");
    pairs.push_back(pair);
  }
  result.full_count = pairs.size();
  if (end < 2 || end > pairs.size())
    throw std::invalid_argument(
        "end must select at least two available frames");
  pairs.resize(end);
  result.pairs = std::move(pairs);
  for (const auto &pair : result.pairs)
    for (const auto &path :
         {result.directory / "images" / filename(pair.index, ".png"),
          result.directory / "pcd" / filename(pair.index, ".pcd")})
      if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("missing input: " + path.string());
  return result;
}

std::vector<RawPoint> read_pcd(const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("cannot read PCD: " + path.string());
  std::map<std::string, std::vector<std::string>> header;
  std::string line, mode;
  while (std::getline(stream, line)) {
    std::istringstream words(line);
    std::string key, value;
    if (!(words >> key) || key[0] == '#')
      continue;
    while (words >> value)
      header[key].push_back(value);
    if (key == "DATA") {
      if (header[key].size() != 1)
        throw std::invalid_argument("invalid PCD DATA");
      mode = header[key][0];
      break;
    }
  }
  const auto &fields = header.at("FIELDS");
  const auto &sizes = header.at("SIZE");
  const auto &types = header.at("TYPE");
  if (fields.size() != sizes.size() || fields.size() != types.size())
    throw std::invalid_argument("invalid PCD fields");
  std::vector<int> counts(fields.size(), 1);
  if (header.count("COUNT")) {
    if (header.at("COUNT").size() != fields.size())
      throw std::invalid_argument("invalid PCD COUNT");
    for (std::size_t i = 0; i < fields.size(); ++i)
      counts[i] = std::stoi(header.at("COUNT")[i]);
  }
  std::size_t stride = 0, components = 0;
  std::array<std::size_t, 3> offsets{}, positions{};
  std::array<int, 3> bytes{};
  std::array<bool, 3> found{};
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const int size = std::stoi(sizes[i]);
    if (size <= 0 || counts[i] <= 0)
      throw std::invalid_argument("invalid PCD size/count");
    for (int axis = 0; axis < 3; ++axis)
      if (fields[i] == std::string(1, "xyz"[axis])) {
        if (found[axis] || types[i] != "F" || counts[i] != 1 ||
            (size != 4 && size != 8))
          throw std::invalid_argument("PCD XYZ must be scalar float32/64");
        found[axis] = true;
        offsets[axis] = stride;
        positions[axis] = components;
        bytes[axis] = size;
      }
    stride += static_cast<std::size_t>(size) * counts[i];
    components += counts[i];
  }
  if (!found[0] || !found[1] || !found[2])
    throw std::invalid_argument("PCD lacks XYZ");
  const std::size_t count = header.count("POINTS")
                                ? std::stoull(header.at("POINTS").at(0))
                                : std::stoull(header.at("WIDTH").at(0)) *
                                      std::stoull(header.at("HEIGHT").at(0));
  std::vector<RawPoint> result;
  result.reserve(count);
  if (mode == "binary") {
    std::vector<char> record(stride);
    for (std::size_t id = 0; id < count; ++id) {
      stream.read(record.data(), static_cast<std::streamsize>(record.size()));
      if (!stream)
        throw std::runtime_error("truncated binary PCD");
      Eigen::Vector3d point;
      for (int a = 0; a < 3; ++a)
        if (bytes[a] == 4) {
          float value;
          std::memcpy(&value, record.data() + offsets[a], 4);
          point[a] = value;
        } else {
          double value;
          std::memcpy(&value, record.data() + offsets[a], 8);
          point[a] = value;
        }
      if (point.allFinite())
        result.push_back({id, point});
    }
  } else if (mode == "ascii") {
    for (std::size_t id = 0; id < count; ++id) {
      Eigen::Vector3d point =
          Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
      std::string token;
      for (std::size_t component = 0; component < components; ++component) {
        if (!(stream >> token))
          throw std::runtime_error("truncated ASCII PCD");
        for (int a = 0; a < 3; ++a)
          if (component == positions[a])
            point[a] = std::stod(token);
      }
      if (point.allFinite())
        result.push_back({id, point});
    }
  } else
    throw std::invalid_argument(
        "only ASCII and uncompressed binary PCD are supported");
  return result;
}

std::vector<RawPoint> Dataset::read_scan(std::size_t frame) const {
  return read_pcd(directory / "pcd" / filename(pairs.at(frame).index, ".pcd"));
}

Packet Dataset::read(std::size_t frame) const {
  const auto index = pairs.at(frame).index;
  Packet result;
  const cv::Mat source =
      cv::imread((directory / "images" / filename(index, ".png")).string(),
                 cv::IMREAD_GRAYSCALE);
  if (source.empty() || source.cols != calibration.width ||
      source.rows != calibration.height)
    throw std::runtime_error("image missing or inconsistent with calibration");
  cv::resize(source, result.image,
             cv::Size(calibration.image_width, calibration.image_height), 0, 0,
             cv::INTER_AREA);
  result.points = read_scan(frame);
  return result;
}

void write_tum(const std::filesystem::path &path, const Dataset &dataset,
               const std::vector<Pose> &poses) {
  if (std::filesystem::exists(path))
    throw std::runtime_error("refusing to overwrite trajectory");
  if (poses.size() > dataset.pairs.size())
    throw std::invalid_argument("more poses than paired frames");
  std::ofstream out(path);
  if (!out)
    throw std::runtime_error("cannot create trajectory");
  out << std::fixed << std::setprecision(9);
  for (std::size_t i = 0; i < poses.size(); ++i) {
    const auto &pose = poses[i];
    if (!pose.matrix().allFinite())
      throw std::invalid_argument("nonfinite output pose");
    const auto q = pose.rotation().toQuaternion();
    const auto &t = pose.translation();
    out << static_cast<double>(dataset.pairs[i].camera_us -
                               dataset.calibration.origin_us) /
               1e6
        << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' ' << q.x() << ' '
        << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
  }
  if (!out)
    throw std::runtime_error("trajectory write failed");
}
} // namespace tracking
