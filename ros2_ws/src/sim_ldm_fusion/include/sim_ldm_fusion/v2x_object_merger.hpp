#ifndef SIM_LDM_FUSION__V2X_OBJECT_MERGER_HPP_
#define SIM_LDM_FUSION__V2X_OBJECT_MERGER_HPP_

#include <autoware_perception_msgs/msg/predicted_objects.hpp>
#include <rclcpp/rclcpp.hpp>

#include <fstream>
#include <mutex>
#include <optional>
#include <string>

namespace sim_ldm_fusion
{

class V2xObjectMerger : public rclcpp::Node
{
public:
  using PredictedObjects = autoware_perception_msgs::msg::PredictedObjects;

  explicit V2xObjectMerger(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void onInternalObjects(const PredictedObjects::SharedPtr msg);
  void onExternalObjects(const PredictedObjects::SharedPtr msg);
  void onFallbackTimer();
  struct CycleLog
  {
    const char * event;
    std::optional<builtin_interfaces::msg::Time> internal_stamp;
    std::optional<size_t> n_internal;
    std::optional<builtin_interfaces::msg::Time> external_stamp;
    std::optional<size_t> n_external;
    std::optional<int64_t> external_age_ms;
    std::optional<size_t> n_appended;
    bool dropped_stale{false};
    std::optional<int64_t> proc_us;
  };
  void writeLog(const rclcpp::Time & now, const CycleLog & row);

  int external_object_stale_ms_{500};

  std::mutex cache_mutex_;
  std::optional<rclcpp::Time> external_received_time_;
  PredictedObjects external_cache_;
  std::optional<rclcpp::Time> last_internal_time_;

  std::ofstream log_;

  rclcpp::Subscription<PredictedObjects>::SharedPtr sub_internal_;
  rclcpp::Subscription<PredictedObjects>::SharedPtr sub_external_;
  rclcpp::Publisher<PredictedObjects>::SharedPtr pub_fused_;
  rclcpp::TimerBase::SharedPtr fallback_timer_;
};

}

#endif
