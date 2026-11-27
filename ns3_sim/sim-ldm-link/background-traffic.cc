#include "background-traffic.h"

#include "ns3/abort.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"

namespace simldm
{

namespace
{

void
SendAndReschedule(ns3::Ptr<ns3::Socket> socket,
                  uint32_t bytes,
                  double period,
                  double jitter,
                  ns3::Ptr<ns3::UniformRandomVariable> u)
{
    socket->Send(ns3::Create<ns3::Packet>(bytes));
    ns3::Simulator::Schedule(ns3::Seconds(period + u->GetValue(-jitter, jitter)),
                             &SendAndReschedule,
                             socket,
                             bytes,
                             period,
                             jitter,
                             u);
}

}

ns3::Ptr<ns3::UniformRandomVariable>
MakeBackgroundJitter()
{
    auto jitter = ns3::CreateObject<ns3::UniformRandomVariable>();
    jitter->SetStream(kBackgroundJitterStream);
    return jitter;
}

void
StartPeriodicSend(ns3::Ptr<ns3::Node> context,
                  ns3::Ptr<ns3::Socket> socket,
                  uint32_t bytes,
                  double rate,
                  double jitterMs,
                  ns3::Ptr<ns3::UniformRandomVariable> jitter)
{
    double period = 1.0 / rate;
    NS_ABORT_MSG_IF(jitterMs * 1e-3 >= period,
                    "bgJitterMs " << jitterMs << " must be shorter than the period 1/bgRate");
    ns3::Simulator::ScheduleWithContext(context->GetId(),
                                        ns3::Seconds(jitter->GetValue(0.0, period)),
                                        &SendAndReschedule,
                                        socket,
                                        bytes,
                                        period,
                                        jitterMs * 1e-3,
                                        jitter);
}

}
