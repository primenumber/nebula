// Copyright 2024 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "nebula_decoders/nebula_decoders_common/angles.hpp"
#include "nebula_decoders/nebula_decoders_common/point_filters/blockage_mask.hpp"
#include "nebula_decoders/nebula_decoders_common/point_filters/downsample_mask.hpp"
#include "nebula_decoders/nebula_decoders_hesai/decoders/angle_corrector.hpp"
#include "nebula_decoders/nebula_decoders_hesai/decoders/functional_safety.hpp"
#include "nebula_decoders/nebula_decoders_hesai/decoders/hesai_packet.hpp"
#include "nebula_decoders/nebula_decoders_hesai/decoders/hesai_scan_decoder.hpp"
#include "nebula_decoders/nebula_decoders_hesai/decoders/packet_loss_detector.hpp"

#include <nebula_common/hesai/hesai_common.hpp>
#include <nebula_common/loggers/logger.hpp>
#include <nebula_common/nebula_common.hpp>
#include <nebula_common/point_types.hpp>
#include <nebula_common/util/stopwatch.hpp>
#include <opencv2/core/simd_intrinsics.hpp>
#include <opencv2/opencv.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/rclcpp.hpp>

#include <boost/range/algorithm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace nebula::drivers
{

static constexpr size_t vec_len = 16;

template <typename SensorT>
class HesaiDecoder : public HesaiScanDecoder
{
private:
  struct ScanCutAngles
  {
    float fov_min;
    float fov_max;
    float scan_emit_angle;
  };

  struct DecodeFrame
  {
    NebulaPointCloudPtr pointcloud;
    uint64_t scan_timestamp_ns{0};
    std::optional<point_filters::BlockageMask> blockage_mask;
  };

  /// @brief Configuration for this decoder
  const std::shared_ptr<const drivers::HesaiSensorConfiguration> sensor_configuration_;

  /// @brief The sensor definition, used for return mode and time offset handling
  SensorT sensor_{};

  /// @brief A function that is called on each decoded pointcloud frame
  pointcloud_callback_t pointcloud_callback_;

  /// @brief Decodes azimuth/elevation angles given calibration/correction data
  typename SensorT::angle_corrector_t angle_corrector_;

  /// @brief Decodes functional safety data for supported sensors
  std::shared_ptr<FunctionalSafetyDecoderTypedBase<typename SensorT::packet_t>>
    functional_safety_decoder_;

  std::shared_ptr<PacketLossDetectorTypedBase<typename SensorT::packet_t>> packet_loss_detector_;

  /// @brief The last decoded packet
  typename SensorT::packet_t packet_;

  ScanCutAngles scan_cut_angles_;
  uint32_t last_azimuth_ = 0;

  std::shared_ptr<loggers::Logger> logger_;

  /// @brief For each channel, its firing offset relative to the block in nanoseconds
  std::array<int, SensorT::packet_t::n_channels> channel_firing_offset_ns_;
  /// @brief For each return mode, the firing offset of each block relative to its packet in
  /// nanoseconds
  std::array<std::array<int, SensorT::packet_t::n_blocks>, SensorT::packet_t::max_returns>
    block_firing_offset_ns_;

  std::optional<point_filters::DownsampleMaskFilter> mask_filter_;

  std::shared_ptr<point_filters::BlockageMaskPlugin> blockage_mask_plugin_;

  /// @brief Decoded data of the frame currently being decoded to
  DecodeFrame decode_frame_;
  /// @brief Decoded data of the frame currently being output
  DecodeFrame output_frame_;

  /// @brief Validates and parse PandarPacket. Checks size and, if present, CRC checksums.
  /// @param packet The incoming PandarPacket
  /// @return Whether the packet was parsed successfully
  bool parse_packet(const std::vector<uint8_t> & packet)
  {
    if (packet.size() < sizeof(typename SensorT::packet_t)) {
      NEBULA_LOG_STREAM(
        logger_->error, "Packet size mismatch: " << packet.size() << " | Expected at least: "
                                                 << sizeof(typename SensorT::packet_t));
      return false;
    }

    if (!std::memcpy(&packet_, packet.data(), sizeof(typename SensorT::packet_t))) {
      logger_->error("Packet memcopy failed");
      return false;
    }

    return true;
  }

  bool is_valid_distance(float distance)
  {
    return !(
      distance < SensorT::min_range || SensorT::max_range < distance ||
      distance < sensor_configuration_->min_range || sensor_configuration_->max_range < distance);
  }

  std::array<float, vec_len> get_and_check_distances(
    const std::array<uint16_t, vec_len> & distances, std::array<uint32_t, vec_len> & valid_mask)
  {
    using namespace cv;
    std::array<float, vec_len> result{};
    const auto dis_unit = v_setall_f32(hesai_packet::get_dis_unit(packet_));
    const auto min_range =
      v_setall_f32(std::max(SensorT::min_range, sensor_configuration_->min_range));
    const auto max_range =
      v_setall_f32(std::min(SensorT::max_range, sensor_configuration_->max_range));
    for (size_t i = 0; i < vec_len; i += 4) {
      const auto distance_v = v_load_expand(distances.data() + i);
      const auto distance_f32 = v_cvt_f32(v_reinterpret_as_s32(distance_v));
      const auto distance_scaled = distance_f32 * dis_unit;
      const auto valid_mask_vec = v_load(valid_mask.data() + i);
      const auto valid_mask_lower = v_reinterpret_as_u32(distance_scaled >= min_range);
      const auto valid_mask_upper = v_reinterpret_as_u32(distance_scaled <= max_range);
      const auto valid_mask_nonzero = v_reinterpret_as_u32(distance_v != v_setall_u32(0));
      const auto valid_mask_merged =
        valid_mask_vec & valid_mask_lower & valid_mask_upper & valid_mask_nonzero;
      v_store(result.data() + i, distance_scaled);
      v_store(valid_mask.data() + i, valid_mask_merged);
    }
    return result;
  }

  std::array<uint32_t, vec_len> angles_are_between(
    float start_angle, float end_angle, const std::array<float, vec_len> & angles)
  {
    using namespace cv;
    alignas(32) std::array<uint32_t, vec_len> result{};
    const auto start = v_setall_f32(start_angle);
    const auto end = v_setall_f32(end_angle);
    const auto start_le_end = start <= end;
    for (size_t i = 0; i < vec_len; i += 4) {
      const auto angle_vec = v_load(angles.data() + i);
      const auto start_le_angle = start <= angle_vec;
      const auto angle_le_end = angle_vec <= end;
      const auto cond1 = start_le_angle & angle_le_end;
      const auto cond2 = start_le_angle | angle_le_end;
      const auto cmp_merged = v_select(start_le_end, cond1, cond2);
      const auto cmp_int = v_reinterpret_as_u32(cmp_merged);
      v_store(result.data() + i, cmp_int);
    }
    return result;
  }

  std::optional<float> get_and_check_distance(
    const typename SensorT::packet_t::body_t::block_t::unit_t & unit)
  {
    float distance = hesai_packet::get_dis_unit(packet_) * unit.distance;
    if (!is_valid_distance(distance)) {
      return std::nullopt;
    }
    return distance;
  }

  NebulaPoint make_point(
    const typename SensorT::packet_t::body_t::block_t::unit_t & unit,

    const CorrectedAngleData & corrected_angle_data, uint64_t packet_timestamp_ns,
    uint64_t scan_timestamp_ns, size_t block_id, size_t channel_id, ReturnType return_type)
  {
    NebulaPoint point;
    float distance = get_distance(unit);
    point.distance = distance;
    point.intensity = unit.reflectivity;
    point.time_stamp =
      get_point_time_relative(scan_timestamp_ns, packet_timestamp_ns, block_id, channel_id);

    point.return_type = static_cast<uint8_t>(return_type);
    point.channel = channel_id;

    // The raw_azimuth and channel are only used as indices, sin/cos functions use the precise
    // corrected angles
    float xy_distance = distance * corrected_angle_data.cos_elevation;
    point.x = xy_distance * corrected_angle_data.sin_azimuth;
    point.y = xy_distance * corrected_angle_data.cos_azimuth;
    point.z = distance * corrected_angle_data.sin_elevation;

    // The driver wrapper converts to degrees, expects radians
    point.azimuth = corrected_angle_data.azimuth_rad;
    point.elevation = corrected_angle_data.elevation_rad;

    return point;
  }

  void convert_single_return(size_t start_block_id)
  {
    uint64_t packet_timestamp_ns = hesai_packet::get_timestamp_ns(packet_);
    uint32_t raw_azimuth = packet_.body.blocks[start_block_id].get_azimuth();

    // If the blockage mask plugin is not present, we can return early if distance checks fail
    const bool filters_can_return_early = !blockage_mask_plugin_;

    auto return_type = sensor_.get_single_return_type(
      static_cast<hesai_packet::return_mode::ReturnMode>(packet_.tail.return_mode));

    for (size_t channel_id = 0; channel_id < SensorT::packet_t::n_channels; ++channel_id) {
      CorrectedAngleData corrected_angle_data =
        angle_corrector_.get_corrected_angle_data(raw_azimuth, channel_id);
      float azimuth = corrected_angle_data.azimuth_rad;

      bool in_fov = angle_is_between(scan_cut_angles_.fov_min, scan_cut_angles_.fov_max, azimuth);
      if (!in_fov) {
        continue;
      }

      bool in_current_scan = true;

      if (
        angle_corrector_.is_inside_overlap(last_azimuth_, raw_azimuth) &&
        angle_is_between(
          scan_cut_angles_.scan_emit_angle, scan_cut_angles_.scan_emit_angle + deg2rad(20),
          azimuth)) {
        in_current_scan = false;
      }

      auto & unit = packet_.body.blocks[start_block_id].units[channel_id];

      bool point_is_valid = true;

      const auto distance_opt = get_and_check_distance(unit);
      if (!distance_opt.has_value()) {
        point_is_valid = false;
      }

      if (filters_can_return_early && !point_is_valid) {
        continue;
      }

      auto & frame = in_current_scan ? decode_frame_ : output_frame_;

      if (frame.blockage_mask) {
        frame.blockage_mask->update(azimuth, channel_id, sensor_.get_blockage_type(unit.distance));
      }

      if (!point_is_valid) {
        continue;
      }

      NebulaPoint point = make_point(
        unit, corrected_angle_data, packet_timestamp_ns, frame.scan_timestamp_ns, start_block_id,
        channel_id, return_type);

      if (!mask_filter_ || !mask_filter_->excluded(point)) {
        frame.pointcloud->emplace_back(point);
      }
    }
  }

  struct NebulaPointSoA
  {
    alignas(32) std::array<float, vec_len> x;
    alignas(32) std::array<float, vec_len> y;
    alignas(32) std::array<float, vec_len> z;
    alignas(32) std::array<float, vec_len> distance;
    alignas(32) std::array<uint8_t, vec_len> intensity;
    alignas(32) std::array<uint8_t, vec_len> return_type;
    alignas(32) std::array<uint16_t, vec_len> channel;
    alignas(32) std::array<float, vec_len> azimuth;
    alignas(32) std::array<float, vec_len> elevation;
    alignas(32) std::array<float, vec_len> time_stamp;
  };

  NebulaPointSoA make_points(
    const std::array<float, vec_len> & distances,
    const std::array<uint8_t, vec_len> & reflectivities,
    const CorrectedAngleDataVec & corrected_angle_data, uint64_t packet_timestamp_ns,
    const std::array<uint32_t, vec_len> & in_current_scan, size_t block_id, size_t channel_id_from,
    const std::array<ReturnType, vec_len> & return_types)
  {
    NebulaPointSoA points;
    const auto time_stamps =
      get_point_times_relative_vec(packet_timestamp_ns, in_current_scan, block_id, channel_id_from);
    for (size_t i = 0; i < vec_len; ++i) {
      float & point_distance = points.distance[i];
      point_distance = distances[i];
      points.intensity[i] = reflectivities[i];
      points.time_stamp[i] = time_stamps[i];

      points.return_type[i] = static_cast<uint8_t>(return_types[i]);
      points.channel[i] = channel_id_from + i;
      // The raw_azimuth and channel are only used as indices, sin/cos functions use the precise
      // corrected angles
      float xy_distance = point_distance * corrected_angle_data.cos_elevation[i];
      points.x[i] = xy_distance * corrected_angle_data.sin_azimuth[i];
      points.y[i] = xy_distance * corrected_angle_data.cos_azimuth[i];
      points.z[i] = point_distance * corrected_angle_data.sin_elevation[i];

      // The driver wrapper converts to degrees, expects radians
      points.azimuth[i] = corrected_angle_data.azimuth_rad[i];
      points.elevation[i] = corrected_angle_data.elevation_rad[i];
    }

    return points;
  }

  void filter_identical_points(
    const std::array<ReturnType, vec_len> & return_types,
    std::array<uint32_t, vec_len> & point_is_valid)
  {
    using namespace cv;
    const auto return_type_identical = v_setall_u32(static_cast<uint32_t>(ReturnType::IDENTICAL));
    for (size_t i = 0; i < vec_len; i += 4) {
      const auto return_type_vec =
        v_load(reinterpret_cast<const uint32_t *>(return_types.data() + i));
      const auto is_identical = return_type_vec == return_type_identical;
      const auto mask = v_reinterpret_as_u32(is_identical);
      v_store(point_is_valid.data() + i, ~mask & v_load(point_is_valid.data() + i));
    }
  }

  void filter_too_close_points(
    const std::array<float, vec_len> & first_distances,
    const std::array<float, vec_len> & second_distances,
    std::array<uint32_t, vec_len> & first_point_is_valid)
  {
    using namespace cv;
    for (size_t i = 0; i < vec_len; i += 4) {
      const auto first_distance_vec =
        v_load(reinterpret_cast<const float *>(first_distances.data() + i));
      const auto second_distance_vec =
        v_load(reinterpret_cast<const float *>(second_distances.data() + i));
      const auto distance_diff = v_absdiff(first_distance_vec, second_distance_vec);
      const auto threshold = v_setall_f32(sensor_configuration_->dual_return_distance_threshold);
      const auto is_below_threshold = distance_diff < threshold;
      const auto mask = v_reinterpret_as_u32(is_below_threshold);
      v_store(first_point_is_valid.data() + i, ~mask & v_load(first_point_is_valid.data() + i));
    }
  }

  void update_blockage_mask(const NebulaPointSoA & points, size_t channel_id)
  {
    for (size_t i = 0; i < vec_len; ++i) {
      auto & frame = decode_frame_;
      if (frame.blockage_mask) {
        frame.blockage_mask->update(
          points.azimuth[i], channel_id + i, sensor_.get_blockage_type(points.distance[i]));
      }
    }
  }

  std::array<NebulaPoint, vec_len> transpose_to_aos(const NebulaPointSoA & points)
  {
    using namespace cv;
    alignas(32) std::array<NebulaPoint, vec_len> point_array;

    // split into 4 sets(0, 1, 2, 3) of 4 points

    // u8 0123
    const auto intensity0123 = v_load(points.intensity.data());
    const auto return_type0123 = v_load(points.return_type.data());
    v_uint8x16 ir01, ir23;
    v_zip(intensity0123, return_type0123, ir01, ir23);

    // u16 01
    const auto channel01 = v_load(points.channel.data());
    v_uint16x8 irc0, irc1;
    v_zip(v_reinterpret_as_u16(ir01), channel01, irc0, irc1);

    // f32 0
    const auto x0 = v_load(points.x.data());
    const auto y0 = v_load(points.y.data());
    v_float32x4 xy0l, xy0h;
    v_zip(x0, y0, xy0l, xy0h);
    const auto z0 = v_load(points.z.data());
    v_uint32x4 zirc0l, zirc0h;
    v_zip(v_reinterpret_as_u32(z0), v_reinterpret_as_u32(irc0), zirc0l, zirc0h);
    const auto distance0 = v_load(reinterpret_cast<const float *>(points.distance.data()));
    const auto time_stamp0 = v_load(reinterpret_cast<const float *>(points.time_stamp.data()));
    v_float32x4 dt0l, dt0h;
    v_zip(distance0, time_stamp0, dt0l, dt0h);
    const auto azimuth0 = v_load(points.azimuth.data());
    const auto elevation0 = v_load(points.elevation.data());
    v_float32x4 ae0l, ae0h;
    v_zip(azimuth0, elevation0, ae0l, ae0h);

    // Store
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[0]), xy0l, v_reinterpret_as_f32(zirc0l), dt0l, ae0l);
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[2]), xy0h, v_reinterpret_as_f32(zirc0h), dt0h, ae0h);

    // f32 1
    const auto x1 = v_load(points.x.data() + 4);
    const auto y1 = v_load(points.y.data() + 4);
    v_float32x4 xy1l, xy1h;
    v_zip(x1, y1, xy1l, xy1h);
    const auto z1 = v_load(points.z.data() + 4);
    v_uint32x4 zirc1l, zirc1h;
    v_zip(v_reinterpret_as_u32(z1), v_reinterpret_as_u32(irc1), zirc1l, zirc1h);
    const auto distance1 = v_load(reinterpret_cast<const float *>(points.distance.data() + 4));
    const auto time_stamp1 = v_load(reinterpret_cast<const float *>(points.time_stamp.data() + 4));
    v_float32x4 dt1l, dt1h;
    v_zip(distance1, time_stamp1, dt1l, dt1h);
    const auto azimuth1 = v_load(points.azimuth.data() + 4);
    const auto elevation1 = v_load(points.elevation.data() + 4);
    v_float32x4 ae1l, ae1h;
    v_zip(azimuth1, elevation1, ae1l, ae1h);

    // Store
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[4]), xy1l, v_reinterpret_as_f32(zirc1l), dt1l, ae1l);
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[6]), xy1h, v_reinterpret_as_f32(zirc1h), dt1h, ae1h);

    // u16 23
    const auto channel23 = v_load(points.channel.data() + 8);
    v_uint16x8 irc2, irc3;
    v_zip(v_reinterpret_as_u16(ir23), channel23, irc2, irc3);

    // f32 2
    const auto x2 = v_load(points.x.data() + 8);
    const auto y2 = v_load(points.y.data() + 8);
    v_float32x4 xy2l, xy2h;
    v_zip(x2, y2, xy2l, xy2h);
    const auto z2 = v_load(points.z.data() + 8);
    v_uint32x4 zirc2l, zirc2h;
    v_zip(v_reinterpret_as_u32(z2), v_reinterpret_as_u32(irc2), zirc2l, zirc2h);
    const auto distance2 = v_load(reinterpret_cast<const float *>(points.distance.data() + 8));
    const auto time_stamp2 = v_load(reinterpret_cast<const float *>(points.time_stamp.data() + 8));
    v_float32x4 dt2l, dt2h;
    v_zip(distance2, time_stamp2, dt2l, dt2h);
    const auto azimuth2 = v_load(points.azimuth.data() + 8);
    const auto elevation2 = v_load(points.elevation.data() + 8);
    v_float32x4 ae2l, ae2h;
    v_zip(azimuth2, elevation2, ae2l, ae2h);

    // Store
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[8]), xy2l, v_reinterpret_as_f32(zirc2l), dt2l, ae2l);
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[10]), xy2h, v_reinterpret_as_f32(zirc2h), dt2h, ae2h);

    // f32 3
    const auto x3 = v_load(points.x.data() + 12);
    const auto y3 = v_load(points.y.data() + 12);
    v_float32x4 xy3l, xy3h;
    v_zip(x3, y3, xy3l, xy3h);
    const auto z3 = v_load(points.z.data() + 12);
    v_uint32x4 zirc3l, zirc3h;
    v_zip(v_reinterpret_as_u32(z3), v_reinterpret_as_u32(irc3), zirc3l, zirc3h);
    const auto distance3 = v_load(reinterpret_cast<const float *>(points.distance.data() + 12));
    const auto time_stamp3 = v_load(reinterpret_cast<const float *>(points.time_stamp.data() + 12));
    v_float32x4 dt3l, dt3h;
    v_zip(distance3, time_stamp3, dt3l, dt3h);
    const auto azimuth3 = v_load(points.azimuth.data() + 12);
    const auto elevation3 = v_load(points.elevation.data() + 12);
    v_float32x4 ae3l, ae3h;
    v_zip(azimuth3, elevation3, ae3l, ae3h);

    // Store
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[12]), xy3l, v_reinterpret_as_f32(zirc3l), dt3l, ae3l);
    v_store_interleave(
      reinterpret_cast<float *>(&point_array[14]), xy3h, v_reinterpret_as_f32(zirc3h), dt3h, ae3h);

    return point_array;
  }

  void push_points(
    const std::array<NebulaPoint, vec_len> & points,
    const std::array<uint32_t, vec_len> & point_is_valid,
    const std::array<uint32_t, vec_len> & in_current_scan)
  {
    using namespace cv;
    for (size_t i = 0; i < vec_len; ++i) {
      if (point_is_valid[i]) {
        auto & frame = in_current_scan[i] ? decode_frame_ : output_frame_;
        if (!mask_filter_ || !mask_filter_->excluded(points[i])) {
          frame.pointcloud->emplace_back(points[i]);
        }
      }
    }
  }

  void convert_dual_return_chunk(
    size_t start_block_id, size_t channel_id, bool is_inside_overlap, uint64_t packet_timestamp_ns,
    uint32_t raw_azimuth)
  {
    CorrectedAngleDataVec corrected_angle_data_vec =
      angle_corrector_.get_corrected_angle_data_vec(raw_azimuth, channel_id);
    alignas(32) std::array<float, vec_len> azimuths(corrected_angle_data_vec.azimuth_rad);

    const auto in_fov =
      angles_are_between(scan_cut_angles_.fov_min, scan_cut_angles_.fov_max, azimuths);
    alignas(32) std::array<uint32_t, vec_len> in_cut_angles = angles_are_between(
      scan_cut_angles_.scan_emit_angle, scan_cut_angles_.scan_emit_angle + deg2rad(20), azimuths);
    alignas(32) std::array<uint32_t, vec_len> in_current_scan;
    for (size_t i = 0; i < vec_len; ++i) {
      in_current_scan[i] = !(is_inside_overlap && in_cut_angles[i]) ? 0xffffffffu : 0u;
    }

    // Find the units corresponding to the same return group as the current one.
    // These are used to find duplicates in multi-return mode.
    alignas(32) const auto first_raw_distances =
      packet_.body.blocks[start_block_id].template extract_distances<vec_len>(channel_id);
    alignas(32) const auto second_raw_distances =
      packet_.body.blocks[start_block_id + 1].template extract_distances<vec_len>(channel_id);
    alignas(32) const auto first_reflectivities =
      packet_.body.blocks[start_block_id].template extract_reflectivities<vec_len>(channel_id);
    alignas(32) const auto second_reflectivities =
      packet_.body.blocks[start_block_id + 1].template extract_reflectivities<vec_len>(channel_id);

    alignas(32) std::array<uint32_t, vec_len> first_point_is_valid = in_fov;
    alignas(32) std::array<uint32_t, vec_len> second_point_is_valid = in_fov;

    alignas(32) const auto first_distances =
      get_and_check_distances(first_raw_distances, first_point_is_valid);
    alignas(32) const auto second_distances =
      get_and_check_distances(second_raw_distances, second_point_is_valid);

    alignas(32) const auto [first_return_types, second_return_types] =
      sensor_.get_dual_return_types(
        static_cast<hesai_packet::return_mode::ReturnMode>(packet_.tail.return_mode),
        first_reflectivities, second_reflectivities);

    // Keep only last of multiple identical points
    filter_identical_points(first_return_types, first_point_is_valid);

    // Keep only last (if any) of multiple points that are too close
    filter_too_close_points(first_distances, second_distances, first_point_is_valid);

    if (std::any_of(first_point_is_valid.begin(), first_point_is_valid.end(), [](uint32_t v) {
          return v != 0;
        })) {
      const auto first_points = make_points(
        first_distances, first_reflectivities, corrected_angle_data_vec, packet_timestamp_ns,
        in_current_scan, start_block_id, channel_id, first_return_types);

      update_blockage_mask(first_points, channel_id);
      alignas(32) const auto first_points_aos = transpose_to_aos(first_points);
      push_points(first_points_aos, first_point_is_valid, in_current_scan);
    }

    if (std::any_of(second_point_is_valid.begin(), second_point_is_valid.end(), [](uint32_t v) {
          return v != 0;
        })) {
      const auto second_points = make_points(
        second_distances, second_reflectivities, corrected_angle_data_vec, packet_timestamp_ns,
        in_current_scan, start_block_id + 1, channel_id, second_return_types);

      update_blockage_mask(second_points, channel_id);
      alignas(32) const auto second_points_aos = transpose_to_aos(second_points);
      push_points(second_points_aos, second_point_is_valid, in_current_scan);
    }
  }

  void convert_dual_return(size_t start_block_id)
  {
    using namespace cv;
    uint64_t packet_timestamp_ns = hesai_packet::get_timestamp_ns(packet_);
    uint32_t raw_azimuth = packet_.body.blocks[start_block_id].get_azimuth();
    bool is_inside_overlap = angle_corrector_.is_inside_overlap(last_azimuth_, raw_azimuth);

    for (size_t channel_id = 0; channel_id < SensorT::packet_t::n_channels; channel_id += vec_len) {
      convert_dual_return_chunk(
        start_block_id, channel_id, is_inside_overlap, packet_timestamp_ns, raw_azimuth);
    }
  }

  void convert_many_returns(size_t start_block_id, size_t n_blocks)
  {
    uint64_t packet_timestamp_ns = hesai_packet::get_timestamp_ns(packet_);
    uint32_t raw_azimuth = packet_.body.blocks[start_block_id].get_azimuth();

    std::vector<const typename SensorT::packet_t::body_t::block_t::unit_t *> return_units;

    // If the blockage mask plugin is not present, we can return early if distance checks fail
    const bool filters_can_return_early = !blockage_mask_plugin_;

    for (size_t channel_id = 0; channel_id < SensorT::packet_t::n_channels; ++channel_id) {
      CorrectedAngleData corrected_angle_data =
        angle_corrector_.get_corrected_angle_data(raw_azimuth, channel_id);
      float azimuth = corrected_angle_data.azimuth_rad;

      bool in_fov = angle_is_between(scan_cut_angles_.fov_min, scan_cut_angles_.fov_max, azimuth);
      if (!in_fov) {
        continue;
      }

      bool in_current_scan = true;

      if (
        angle_corrector_.is_inside_overlap(last_azimuth_, raw_azimuth) &&
        angle_is_between(
          scan_cut_angles_.scan_emit_angle, scan_cut_angles_.scan_emit_angle + deg2rad(20),
          azimuth)) {
        in_current_scan = false;
      }

      // Find the units corresponding to the same return group as the current one.
      // These are used to find duplicates in multi-return mode.
      return_units.clear();
      for (size_t block_offset = 0; block_offset < n_blocks; ++block_offset) {
        return_units.push_back(
          &packet_.body.blocks[block_offset + start_block_id].units[channel_id]);
      }

      for (size_t block_offset = 0; block_offset < n_blocks; ++block_offset) {
        auto & unit = *return_units[block_offset];

        bool point_is_valid = true;

        const auto distance_opt = get_and_check_distance(unit);
        if (!distance_opt.has_value()) {
          point_is_valid = false;
        }
        const float distance = distance_opt.value();

        auto return_type = sensor_.get_return_type(
          static_cast<hesai_packet::return_mode::ReturnMode>(packet_.tail.return_mode),
          block_offset, return_units);

        // Keep only last of multiple identical points
        if (return_type == ReturnType::IDENTICAL && block_offset != n_blocks - 1) {
          point_is_valid = false;
        }

        // Keep only last (if any) of multiple points that are too close
        if (block_offset != n_blocks - 1) {
          bool is_below_multi_return_threshold = false;

          for (size_t return_idx = 0; return_idx < n_blocks; ++return_idx) {
            if (return_idx == block_offset) {
              continue;
            }

            if (
              fabsf(get_distance(*return_units[return_idx]) - distance) <
              sensor_configuration_->dual_return_distance_threshold) {
              is_below_multi_return_threshold = true;
              break;
            }
          }

          if (is_below_multi_return_threshold) {
            point_is_valid = false;
          }
        }

        if (filters_can_return_early && !point_is_valid) {
          continue;
        }

        auto & frame = in_current_scan ? decode_frame_ : output_frame_;

        if (frame.blockage_mask) {
          frame.blockage_mask->update(
            azimuth, channel_id, sensor_.get_blockage_type(unit.distance));
        }

        if (!point_is_valid) {
          continue;
        }

        NebulaPoint point = make_point(
          unit, corrected_angle_data, packet_timestamp_ns, frame.scan_timestamp_ns,
          start_block_id + block_offset, channel_id, return_type);

        if (!mask_filter_ || !mask_filter_->excluded(point)) {
          frame.pointcloud->emplace_back(point);
        }
      }
    }
  }

  /// @brief Converts a group of returns (i.e. 1 for single return, 2 for dual return, etc.) to
  /// points and appends them to the point cloud
  /// @param start_block_id The first block in the group of returns
  /// @param n_blocks The number of returns in the group (has to align with the `n_returns` field in
  /// the packet footer)
  void convert_returns(size_t start_block_id, size_t n_blocks)
  {
    switch (n_blocks) {
      case 1:
        convert_single_return(start_block_id);
        break;
      case 2:
        convert_dual_return(start_block_id);
        break;
      default:
        convert_many_returns(start_block_id, n_blocks);
    }
  }

  /// @brief Get the distance of the given unit in meters
  float get_distance(const typename SensorT::packet_t::body_t::block_t::unit_t & unit)
  {
    return unit.distance * hesai_packet::get_dis_unit(packet_);
  }

  /// @brief Get timestamp of point in nanoseconds, relative to scan timestamp. Includes firing time
  /// offset correction for channel and block
  /// @param scan_timestamp_ns Start timestamp of the current scan in nanoseconds
  /// @param packet_timestamp_ns The timestamp of the current PandarPacket in nanoseconds
  /// @param block_id The block index of the point
  /// @param channel_id The channel index of the point
  uint32_t get_point_time_relative(
    uint64_t scan_timestamp_ns, uint64_t packet_timestamp_ns, size_t block_id, size_t channel_id)
  {
    auto point_to_packet_offset_ns =
      sensor_.get_packet_relative_point_time_offset(block_id, channel_id, packet_);
    auto packet_to_scan_offset_ns = static_cast<uint32_t>(packet_timestamp_ns - scan_timestamp_ns);
    return packet_to_scan_offset_ns + point_to_packet_offset_ns;
  }

  std::array<uint32_t, vec_len> get_point_times_relative_vec(
    uint64_t packet_timestamp_ns, const std::array<uint32_t, vec_len> & in_current_scan,
    size_t block_id, size_t channel_id_from)
  {
    using namespace cv;
    alignas(32) std::array<uint32_t, vec_len> result;
    const auto decode_packet_to_scan_offset_ns =
      static_cast<uint32_t>(packet_timestamp_ns - decode_frame_.scan_timestamp_ns);
    const auto output_packet_to_scan_offset_ns =
      static_cast<uint32_t>(packet_timestamp_ns - output_frame_.scan_timestamp_ns);
    alignas(32) const auto point_to_packet_offset_ns =
      sensor_.get_packet_relative_point_time_offsets(block_id, channel_id_from, packet_);
    for (size_t i = 0; i < vec_len; i += 4) {
      const auto in_current_scan_vec = v_load(in_current_scan.data() + i);
      const auto packet_to_scan_offset_ns = v_select(
        in_current_scan_vec, v_setall_u32(decode_packet_to_scan_offset_ns),
        v_setall_u32(output_packet_to_scan_offset_ns));
      const auto point_time_relative = v_reinterpret_as_u32(
        v_reinterpret_as_s32(packet_to_scan_offset_ns) +
        v_load(point_to_packet_offset_ns.data() + i));
      v_store(result.data() + i, point_time_relative);
    }
    return result;
  }

  DecodeFrame initialize_frame() const
  {
    DecodeFrame frame = {std::make_shared<NebulaPointCloud>(), 0, std::nullopt};
    frame.pointcloud->reserve(SensorT::max_scan_buffer_points);

    if (blockage_mask_plugin_) {
      frame.blockage_mask = point_filters::BlockageMask(
        SensorT::fov_mdeg.azimuth, blockage_mask_plugin_->get_bin_width_mdeg(),
        SensorT::packet_t::n_channels);
    }

    return frame;
  }

  /// @brief Called when a scan is complete, published and then clears the output frame.
  void on_scan_complete()
  {
    double scan_timestamp_s = static_cast<double>(output_frame_.scan_timestamp_ns) * 1e-9;

    if (pointcloud_callback_) {
      pointcloud_callback_(output_frame_.pointcloud, scan_timestamp_s);
    }

    if (blockage_mask_plugin_ && output_frame_.blockage_mask) {
      blockage_mask_plugin_->callback_and_reset(
        output_frame_.blockage_mask.value(), scan_timestamp_s);
    }

    output_frame_.pointcloud->clear();
  }

public:
  /// @brief Constructor
  /// @param sensor_configuration SensorConfiguration for this decoder
  /// @param correction_data Calibration data for this decoder
  explicit HesaiDecoder(
    const std::shared_ptr<const HesaiSensorConfiguration> & sensor_configuration,
    const std::shared_ptr<const typename SensorT::angle_corrector_t::correction_data_t> &
      correction_data,
    const std::shared_ptr<loggers::Logger> & logger,
    const std::shared_ptr<FunctionalSafetyDecoderTypedBase<typename SensorT::packet_t>> &
      functional_safety_decoder,
    const std::shared_ptr<PacketLossDetectorTypedBase<typename SensorT::packet_t>> &
      packet_loss_detector,
    std::shared_ptr<point_filters::BlockageMaskPlugin> blockage_mask_plugin)
  : sensor_configuration_(sensor_configuration),
    angle_corrector_(
      correction_data, sensor_configuration_->cloud_min_angle,
      sensor_configuration_->cloud_max_angle, sensor_configuration_->cut_angle),
    functional_safety_decoder_(functional_safety_decoder),
    packet_loss_detector_(packet_loss_detector),
    scan_cut_angles_(
      {deg2rad(sensor_configuration_->cloud_min_angle),
       deg2rad(sensor_configuration_->cloud_max_angle), deg2rad(sensor_configuration_->cut_angle)}),
    logger_(logger),
    blockage_mask_plugin_(std::move(blockage_mask_plugin)),
    decode_frame_(initialize_frame()),
    output_frame_(initialize_frame())
  {
    if (sensor_configuration->downsample_mask_path) {
      mask_filter_ = point_filters::DownsampleMaskFilter(
        sensor_configuration->downsample_mask_path.value(), SensorT::fov_mdeg.azimuth,
        SensorT::peak_resolution_mdeg.azimuth, SensorT::packet_t::n_channels,
        logger_->child("Downsample Mask"), true, sensor_.get_dither_transform());
    }
  }

  void set_pointcloud_callback(pointcloud_callback_t callback) override
  {
    pointcloud_callback_ = std::move(callback);
  }

  PacketDecodeResult unpack(const std::vector<uint8_t> & packet) override
  {
    util::Stopwatch decode_watch;

    if (!parse_packet(packet)) {
      return {PerformanceCounters{decode_watch.elapsed_ns(), 0}, DecodeError::PACKET_PARSE_FAILED};
    }

    if (packet_loss_detector_) {
      packet_loss_detector_->update(packet_);
    }

    // Even if the checksums of other parts of the packet are invalid, functional safety info
    // is still checked. This is a null-op for sensors that do not support functional safety.
    if (functional_safety_decoder_) {
      functional_safety_decoder_->update(packet_);
    }

    // FYI: This is where the CRC would be checked. Since this caused performance issues in the
    // past, and since the frame check sequence of the packet is already checked by the NIC, we skip
    // it here.

    // This is the first scan, set scan timestamp to whatever packet arrived first
    if (decode_frame_.scan_timestamp_ns == 0) {
      decode_frame_.scan_timestamp_ns =
        hesai_packet::get_timestamp_ns(packet_) +
        sensor_.get_earliest_point_time_offset_for_block(0, packet_);
    }

    bool did_scan_complete = false;

    const size_t n_returns = hesai_packet::get_n_returns(packet_.tail.return_mode);
    for (size_t block_id = 0; block_id < SensorT::packet_t::n_blocks; block_id += n_returns) {
      auto block_azimuth = packet_.body.blocks[block_id].get_azimuth();

      if (angle_corrector_.passed_timestamp_reset_angle(last_azimuth_, block_azimuth)) {
        uint64_t new_scan_timestamp_ns =
          hesai_packet::get_timestamp_ns(packet_) +
          sensor_.get_earliest_point_time_offset_for_block(block_id, packet_);

        if (sensor_configuration_->cut_angle == sensor_configuration_->cloud_max_angle) {
          // In the non-360 deg case, if the cut angle and FoV end coincide, the old pointcloud has
          // already been swapped and published before the timestamp reset angle is reached. Thus,
          // the `decode` pointcloud is now empty and will be decoded to. Reset its timestamp.
          decode_frame_.scan_timestamp_ns = new_scan_timestamp_ns;
          decode_frame_.pointcloud->clear();
        } else {
          // When not cutting at the end of the FoV (i.e. the FoV is 360 deg or a cut occurs
          // somewhere within a non-360 deg FoV), the current scan is still being decoded to the
          // `decode` pointcloud but at the same time, points for the next pointcloud are arriving
          // and will be decoded to the `output` pointcloud (please forgive the naming for now).
          // Thus, reset the output pointcloud's timestamp.
          output_frame_.scan_timestamp_ns = new_scan_timestamp_ns;
        }
      }

      if (!angle_corrector_.is_inside_fov(last_azimuth_, block_azimuth)) {
        last_azimuth_ = block_azimuth;
        continue;
      }

      convert_returns(block_id, n_returns);

      if (angle_corrector_.passed_emit_angle(last_azimuth_, block_azimuth)) {
        // The current `decode` pointcloud is ready for publishing, swap buffers to continue with
        // the `output` pointcloud as the `decode` pointcloud.
        std::swap(decode_frame_, output_frame_);
        did_scan_complete = true;
      }

      last_azimuth_ = block_azimuth;
    }

    uint64_t decode_duration_ns = decode_watch.elapsed_ns();
    uint64_t callbacks_duration_ns = 0;

    if (did_scan_complete) {
      util::Stopwatch callback_watch;
      on_scan_complete();
      callbacks_duration_ns = callback_watch.elapsed_ns();
    }

    PacketMetadata metadata;
    metadata.packet_timestamp_ns = hesai_packet::get_timestamp_ns(packet_);
    metadata.did_scan_complete = did_scan_complete;
    return {PerformanceCounters{decode_duration_ns, callbacks_duration_ns}, metadata};
  }
};

}  // namespace nebula::drivers
