#include "sim_ldm_fusion/v2x_object_merger.hpp"

#include <chrono>
#include <functional>
#include <utility>

namespace sim_ldm_fusion
{

namespace
{

constexpr int kDefaultExternalObjectStaleMs = 500;
constexpr int kFallbackTimerMs = 200;

constexpr char kLogColumns[] =
  "t_wall_us,t_now_ns,event,internal_stamp_sec,internal_stamp_nanosec,n_internal,external_stamp_sec,"
  "external_stamp_nanosec,n_external,external_age_ms,n_appended,dropped_stale,proc_us\n";

int64_t wallNowUs()
{
  return std::chrono::duration_cast<std::chrono::microseconds>(
           std::chrono::system_clock::now().time_since_epoch())
    .count();
}

template <typename T>
std::string field(const std::optional<T> & value)
{
  return value.has_value() ? std::to_string(*value) : std::string();
}

}

V2xObjectMerger::V2xObjectMerger(const rclcpp::NodeOptions & options)
: rclcpp::Node("sim_ldm_v2x_object_merger", options)
{
  external_object_stale_ms_ =
    declare_parameter("external_object_stale_ms", kDefaultExternalObjectStaleMs);
  if (external_object_stale_ms_ < 0) {
    RCLCPP_WARN(
      get_logger(), "external_object_stale_ms must be non-negative. Falling back to %d ms.",
      kDefaultExternalObjectStaleMs);
    external_object_stale_ms_ = kDefaultExternalObjectStaleMs;
  }
  const auto log_dir = declare_parameter("log_dir", std::string());
  if (!log_dir.empty()) {
    log_.open(log_dir + "/merger.csv");
    log_ << kLogColumns << std::flush;
  }

  sub_internal_ = create_subscription<PredictedObjects>(
    "/perception/object_recognition/objects", rclcpp::QoS(10),
    std::bind(&V2xObjectMerger::onInternalObjects, this, std::placeholders::_1));
  sub_external_ = create_subscription<PredictedObjects>(
    "/external/v2x/objects", rclcpp::QoS(10),
    std::bind(&V2xObjectMerger::onExternalObjects, this, std::placeholders::_1));
  pub_fused_ =
    create_publisher<PredictedObjects>("/perception/object_recognition/objects_fused", rclcpp::QoS(10));
  fallback_timer_ = create_wall_timer(
    std::chrono::milliseconds(kFallbackTimerMs), std::bind(&V2xObjectMerger::onFallbackTimer, this));

  RCLCPP_INFO(
    get_logger(), "Configured: external_object_stale_ms=%d, fallback_timer_ms=%d, use_sim_time=%s",
    external_object_stale_ms_, kFallbackTimerMs,
    get_parameter("use_sim_time").as_bool() ? "true" : "false");
}

void V2xObjectMerger::onInternalObjects(const PredictedObjects::SharedPtr msg)
{
  const auto started = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    last_internal_time_ = this->now();
  }

  auto fused = *msg;
  const auto now = this->now();
  CycleLog row{"fused", msg->header.stamp, msg->objects.size(), {}, {}, {}, 0, false, {}};

  PredictedObjects external_snapshot;
  bool has_fresh_external = false;
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (external_received_time_.has_value()) {
      const auto age_ms = (now - *external_received_time_).nanoseconds() / 1'000'000;
      row.external_stamp = external_cache_.header.stamp;
      row.n_external = external_cache_.objects.size();
      row.external_age_ms = age_ms;
      if (age_ms <= external_object_stale_ms_) {
        external_snapshot = external_cache_;
        has_fresh_external = true;
      } else {
        external_cache_.objects.clear();
        external_received_time_.reset();
        row.dropped_stale = true;
      }
    }
  }

  if (has_fresh_external) {
    fused.objects.reserve(fused.objects.size() + external_snapshot.objects.size());
    for (const auto & external_object : external_snapshot.objects) {
      fused.objects.push_back(external_object);
    }
    row.n_appended = external_snapshot.objects.size();
  }
  pub_fused_->publish(fused);
  row.proc_us =
    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started)
      .count();
  writeLog(now, row);
}

void V2xObjectMerger::onExternalObjects(const PredictedObjects::SharedPtr msg)
{
  const auto now = this->now();
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    external_cache_ = *msg;
    external_received_time_ = now;
  }
  writeLog(now, {"external", {}, {}, msg->header.stamp, msg->objects.size(), {}, {}, false, {}});
}

void V2xObjectMerger::onFallbackTimer()
{
  const auto started = std::chrono::steady_clock::now();
  const auto now = this->now();
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (
      last_internal_time_.has_value() &&
      (now - *last_internal_time_).nanoseconds() / 1'000'000 <= external_object_stale_ms_) {
      return;
    }
  }

  PredictedObjects fused;
  fused.header.stamp = now;
  fused.header.frame_id = "map";
  CycleLog row{"fallback", {}, {}, {}, {}, {}, {}, false, {}};
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (!external_received_time_.has_value()) {
      return;
    }
    const auto age_ms = (now - *external_received_time_).nanoseconds() / 1'000'000;
    if (age_ms > external_object_stale_ms_ || external_cache_.objects.empty()) {
      return;
    }
    fused.objects = external_cache_.objects;
    row.external_stamp = external_cache_.header.stamp;
    row.n_external = external_cache_.objects.size();
    row.external_age_ms = age_ms;
    row.n_appended = external_cache_.objects.size();
  }
  pub_fused_->publish(fused);
  row.proc_us =
    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started)
      .count();
  writeLog(now, row);
}

void V2xObjectMerger::writeLog(const rclcpp::Time & now, const CycleLog & row)
{
  if (!log_.is_open()) {
    return;
  }
  const auto sec = [](const auto & stamp) {
    return stamp.has_value() ? std::to_string(stamp->sec) : std::string();
  };
  const auto nanosec = [](const auto & stamp) {
    return stamp.has_value() ? std::to_string(stamp->nanosec) : std::string();
  };
  log_ << wallNowUs() << ',' << now.nanoseconds() << ',' << row.event << ',' << sec(row.internal_stamp)
       << ',' << nanosec(row.internal_stamp) << ',' << field(row.n_internal) << ','
       << sec(row.external_stamp) << ',' << nanosec(row.external_stamp) << ',' << field(row.n_external)
       << ',' << field(row.external_age_ms) << ',' << field(row.n_appended) << ','
       << (row.dropped_stale ? 1 : 0) << ',' << field(row.proc_us) << '\n'
       << std::flush;
}

}
