#ifndef SIM_LDM_LINK_CELL_COMMON_H
#define SIM_LDM_LINK_CELL_COMMON_H

#include "options.h"
#include "radio-setup.h"

#include "ns3/ipv4-interface-container.h"
#include "ns3/node-container.h"

#include <functional>
#include <memory>
#include <set>
#include <string>

namespace simldm
{

void InstallCellMobility(ns3::Ptr<ns3::Node> bs,
                         ns3::Ptr<ns3::Node> ego,
                         const ns3::NodeContainer& background,
                         const Scenario& scenario);

class AttachTracker
{
  public:
    explicit AttachTracker(uint32_t nUes);

    void OnDrbCreated(uint64_t imsi, uint16_t cellId, uint16_t rnti, uint8_t lcid);

    void WhenReady(std::function<void()> ready);

    void SetOnAllAttached(std::function<void()> onAllAttached);

    int64_t AttachedSimUs() const
    {
        return m_attachedSimUs;
    }

  private:
    void Fire();

    uint32_t m_nUes;
    std::set<uint64_t> m_attached;
    int64_t m_attachedSimUs{-1};
    std::function<void()> m_ready;
    std::function<void()> m_onAllAttached;
};

struct BackgroundCounters
{
    uint64_t packetsReceived{0};
    uint64_t bytesReceived{0};
    int64_t startSimUs{-1};
};

void StartBackgroundDownlink(ns3::Ptr<ns3::Node> server,
                             const ns3::NodeContainer& background,
                             const ns3::Ipv4InterfaceContainer& backgroundAddresses,
                             const Options& options,
                             std::shared_ptr<BackgroundCounters> counters);

std::string AttributeDefault(const std::string& type, const std::string& attribute);

void FinishCellSetup(RadioSetup& setup,
                     ns3::Ptr<ns3::Node> server,
                     ns3::Ptr<ns3::Node> bs,
                     ns3::Ptr<ns3::Node> ego,
                     const ns3::NodeContainer& background,
                     const ns3::Ipv4InterfaceContainer& ueAddresses,
                     std::shared_ptr<AttachTracker> tracker,
                     const Options& options);

}

#endif
