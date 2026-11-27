#ifndef SIM_LDM_LINK_BACKGROUND_TRAFFIC_H
#define SIM_LDM_LINK_BACKGROUND_TRAFFIC_H

#include "ns3/node.h"
#include "ns3/random-variable-stream.h"
#include "ns3/socket.h"

#include <cstdint>

namespace simldm
{

constexpr uint16_t kBackgroundPort = 4001;
constexpr int64_t kBackgroundJitterStream = 1001;
constexpr int64_t kTxJitterStream = 1002;

ns3::Ptr<ns3::UniformRandomVariable> MakeBackgroundJitter();

void StartPeriodicSend(ns3::Ptr<ns3::Node> context,
                       ns3::Ptr<ns3::Socket> socket,
                       uint32_t bytes,
                       double rate,
                       double jitterMs,
                       ns3::Ptr<ns3::UniformRandomVariable> jitter);

}

#endif
