#include "sim_ldm_fusion/v2x_object_merger.hpp"

#include <gtest/gtest.h>
#include <rosgraph_msgs/msg/clock.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using autoware_perception_msgs::msg::PredictedObject;
using autoware_perception_msgs::msg::PredictedObjects;
using namespace std::chrono_literals;

namespace
{

PredictedObjects objects(int32_t stamp_sec, const std::vector<double> & xs)
{
  PredictedObjects msg;
  msg.header.stamp.sec = stamp_sec;
  msg.header.frame_id = "map";
  for (const auto x : xs) {
    PredictedObject object;
    object.kinematics.initial_pose_with_covariance.pose.position.x = x;
    msg.objects.push_back(object);
  }
  return msg;
}

std::vector<double> xs_of(const PredictedObjects & msg)
{
  std::vector<double> xs;
  for (const auto & object : msg.objects) {
    xs.push_back(object.kinematics.initial_pose_with_covariance.pose.position.x);
  }
  return xs;
}

class MergerTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    log_dir_ = std::filesystem::temp_directory_path() /
               ("sim_ldm_fusion_test_" + std::to_string(::getpid()) + "_" +
                ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::create_directories(log_dir_);
    merger_ = std::make_shared<sim_ldm_fusion::V2xObjectMerger>(
      rclcpp::NodeOptions().parameter_overrides(
        {rclcpp::Parameter("use_sim_time", true), rclcpp::Parameter("log_dir", log_dir_.string())}));
    peer_ = std::make_shared<rclcpp::Node>("merger_test_peer");
    clock_pub_ = peer_->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    internal_pub_ =
      peer_->create_publisher<PredictedObjects>("/perception/object_recognition/objects", rclcpp::QoS(10));
    external_pub_ = peer_->create_publisher<PredictedObjects>("/external/v2x/objects", rclcpp::QoS(10));
    fused_sub_ = peer_->create_subscription<PredictedObjects>(
      "/perception/object_recognition/objects_fused", rclcpp::QoS(10),
      [this](PredictedObjects::SharedPtr msg) { fused_.push_back(*msg); });
    executor_.add_node(merger_);
    executor_.add_node(peer_);
    ASSERT_TRUE(spinUntil([this] {
      return internal_pub_->get_subscription_count() > 0 && external_pub_->get_subscription_count() > 0 &&
             fused_sub_->get_publisher_count() > 0 && clock_pub_->get_subscription_count() > 0;
    }));
  }

  void TearDown() override
  {
    executor_.remove_node(merger_);
    executor_.remove_node(peer_);
    merger_.reset();
    std::filesystem::remove_all(log_dir_);
  }

  template <typename Condition>
  bool spinUntil(Condition condition, std::chrono::milliseconds timeout = 3000ms)
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      executor_.spin_some(10ms);
      if (condition()) {
        return true;
      }
      std::this_thread::sleep_for(1ms);
    }
    return condition();
  }

  void spinFor(std::chrono::milliseconds duration)
  {
    spinUntil([] { return false; }, duration);
  }

  void setSimTime(int64_t ns)
  {
    rosgraph_msgs::msg::Clock clock;
    clock.clock = rclcpp::Time(ns, RCL_ROS_TIME);
    clock_pub_->publish(clock);
    ASSERT_TRUE(spinUntil([&] { return merger_->now().nanoseconds() == ns; }));
  }

  void sendExternal(const PredictedObjects & msg)
  {
    const auto before = countLogRows("external");
    external_pub_->publish(msg);
    ASSERT_TRUE(spinUntil([&] { return countLogRows("external") > before; }));
  }

  PredictedObjects sendInternal(const PredictedObjects & msg)
  {
    const auto before = fused_.size();
    internal_pub_->publish(msg);
    EXPECT_TRUE(spinUntil([&] { return fused_.size() > before; }));
    return fused_.back();
  }

  std::vector<std::string> logRows()
  {
    std::ifstream in(log_dir_ / "merger.csv");
    std::vector<std::string> rows;
    for (std::string line; std::getline(in, line);) {
      rows.push_back(line);
    }
    return rows;
  }

  size_t countLogRows(const std::string & event)
  {
    size_t n = 0;
    for (const auto & row : logRows()) {
      n += row.find("," + event + ",") != std::string::npos;
    }
    return n;
  }

  std::filesystem::path log_dir_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  std::shared_ptr<sim_ldm_fusion::V2xObjectMerger> merger_;
  rclcpp::Node::SharedPtr peer_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
  rclcpp::Publisher<PredictedObjects>::SharedPtr internal_pub_;
  rclcpp::Publisher<PredictedObjects>::SharedPtr external_pub_;
  rclcpp::Subscription<PredictedObjects>::SharedPtr fused_sub_;
  std::vector<PredictedObjects> fused_;
};

constexpr int64_t kSecond = 1'000'000'000;
constexpr int64_t kMs = 1'000'000;

}

TEST_F(MergerTest, FreshV2xObjectsAreAppendedAfterTheOnboardObjectsUnderTheOnboardHeader)
{
  setSimTime(10 * kSecond);
  sendExternal(objects(9, {100.0}));
  const auto fused = sendInternal(objects(10, {1.0, 2.0}));
  EXPECT_EQ(xs_of(fused), (std::vector<double>{1.0, 2.0, 100.0}));
  EXPECT_EQ(fused.header.stamp.sec, 10);
}

TEST_F(MergerTest, OnboardOutputIsForwardedUnchangedWithoutV2xObjects)
{
  setSimTime(10 * kSecond);
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0, 2.0}))), (std::vector<double>{1.0, 2.0}));
}

TEST_F(MergerTest, TheSameObjectFromBothSourcesIsKeptTwice)
{
  setSimTime(10 * kSecond);
  sendExternal(objects(10, {1.0}));
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0}))), (std::vector<double>{1.0, 1.0}));
}

TEST_F(MergerTest, OnlyTheLastReceivedV2xMessageIsAppended)
{
  setSimTime(10 * kSecond);
  sendExternal(objects(9, {100.0, 101.0}));
  sendExternal(objects(10, {200.0}));
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0}))), (std::vector<double>{1.0, 200.0}));
}

TEST_F(MergerTest, V2xObjectsAreNoLongerAppendedOnceMoreThan500MsHavePassedSinceTheyWereReceived)
{
  setSimTime(10 * kSecond);
  sendExternal(objects(10, {100.0}));
  setSimTime(10 * kSecond + 500 * kMs + 999'999);
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0}))), (std::vector<double>{1.0, 100.0}));
  setSimTime(10 * kSecond + 501 * kMs);
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0}))), (std::vector<double>{1.0}));
  setSimTime(10 * kSecond + 100 * kMs);
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0}))), (std::vector<double>{1.0}));
  sendExternal(objects(10, {300.0}));
  EXPECT_EQ(xs_of(sendInternal(objects(10, {1.0}))), (std::vector<double>{1.0, 300.0}));
}

TEST_F(MergerTest, NothingIsPublishedWhenOnlyV2xObjectsArriveWhileTheOnboardOutputKeepsComing)
{
  setSimTime(10 * kSecond);
  sendInternal(objects(10, {1.0}));
  const auto published = fused_.size();
  sendExternal(objects(10, {100.0}));
  sendExternal(objects(10, {101.0}));
  spinFor(450ms);
  EXPECT_EQ(fused_.size(), published);
}

TEST_F(MergerTest, V2xObjectsAloneArePublishedWhenTheOnboardOutputStopsForMoreThan500Ms)
{
  setSimTime(10 * kSecond);
  sendInternal(objects(10, {1.0}));
  setSimTime(10 * kSecond + 600 * kMs);
  sendExternal(objects(10, {100.0}));
  const auto published = fused_.size();
  ASSERT_TRUE(spinUntil([&] { return fused_.size() > published; }, 1000ms));
  EXPECT_EQ(xs_of(fused_.back()), (std::vector<double>{100.0}));
  EXPECT_EQ(fused_.back().header.frame_id, "map");
  EXPECT_EQ(rclcpp::Time(fused_.back().header.stamp).nanoseconds(), 10 * kSecond + 600 * kMs);
}

TEST_F(MergerTest, NoFallbackOutputWithoutFreshV2xObjects)
{
  setSimTime(10 * kSecond);
  sendExternal(objects(10, {100.0}));
  setSimTime(11 * kSecond);
  spinFor(450ms);
  EXPECT_TRUE(fused_.empty());
}

TEST_F(MergerTest, EachCycleIsLoggedWithTheAgeOfTheV2xObjectsAndWhetherTheyWereAppended)
{
  setSimTime(10 * kSecond);
  sendExternal(objects(9, {100.0, 101.0}));
  setSimTime(10 * kSecond + 120 * kMs);
  sendInternal(objects(10, {1.0}));
  setSimTime(10 * kSecond + 700 * kMs);
  sendInternal(objects(10, {1.0}));
  const auto rows = logRows();
  ASSERT_EQ(rows.size(), 4U);
  EXPECT_EQ(
    rows[0],
    "t_wall_us,t_now_ns,event,internal_stamp_sec,internal_stamp_nanosec,n_internal,external_stamp_sec,"
    "external_stamp_nanosec,n_external,external_age_ms,n_appended,dropped_stale,proc_us");
  const auto tail = [](const std::string & row) { return row.substr(row.find(',', row.find(',') + 1) + 1); };
  EXPECT_EQ(tail(rows[1]), "external,,,,9,0,2,,,0,");
  EXPECT_EQ(tail(rows[2]).substr(0, std::string("fused,10,0,1,9,0,2,120,2,0,").size()), "fused,10,0,1,9,0,2,120,2,0,");
  EXPECT_EQ(tail(rows[3]).substr(0, std::string("fused,10,0,1,9,0,2,700,0,1,").size()), "fused,10,0,1,9,0,2,700,0,1,");
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  ::setenv("ROS_DOMAIN_ID", "232", 1);
  rclcpp::init(argc, argv);
  const auto result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
