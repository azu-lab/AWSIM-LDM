#include "background-traffic.h"
#include "control-channel.h"
#include "lag-monitor.h"
#include "ldm-link.h"
#include "options.h"
#include "radio-setup.h"

#include "ns3/config-store-module.h"
#include "ns3/core-module.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

using namespace ns3;
using namespace simldm;

namespace
{

struct RunState
{
    std::string runId;
    bool ready{false};
    bool helloReceived{false};
    int64_t readySimUs{-1};
    std::string stopReason;
    int64_t wallUsAtSimZero{0};
};

nlohmann::json
ToJson(const Vector& v)
{
    return {v.x, v.y, v.z};
}

void
WriteJson(const std::string& path, const nlohmann::json& doc)
{
    std::ofstream out(path);
    NS_ABORT_MSG_IF(!out, "cannot write " << path);
    out << doc.dump(2) << '\n';
}

void
SaveAttributes(const std::string& path)
{
    Config::SetDefault("ns3::ConfigStore::Filename", StringValue(path));
    Config::SetDefault("ns3::ConfigStore::FileFormat", StringValue("RawText"));
    Config::SetDefault("ns3::ConfigStore::Mode", StringValue("Save"));
    ConfigStore store;
    store.ConfigureDefaults();
    store.ConfigureAttributes();
}

nlohmann::json
MakeConfig(const Options& o,
           const OptionTable& table,
           const std::vector<std::string>& args,
           const Scenario& scenario,
           const RadioSetup& radio,
           const RunState& state)
{
    nlohmann::json background = nlohmann::json::array();
    for (const auto& p : scenario.background)
    {
        background.push_back(ToJson(p));
    }
    nlohmann::json rsus = nlohmann::json::array();
    for (const auto& p : scenario.rsus)
    {
        rsus.push_back(ToJson(p));
    }
    return {
        {"program", "sim-ldm-link"},
        {"protocol_version", kProtocolVersion},
        {"ns3_version", SIM_LDM_NS3_VERSION},
        {"nr_version", SIM_LDM_NR_VERSION},
        {"run_id", state.runId},
        {"mode", o.mode},
        {"tech", o.tech},
        {"realtime", o.IsBridge() || o.realtime},
        {"senders", radio.senders.size()},
        {"rng", {{"seed", RngSeedManager::GetSeed()}, {"run", RngSeedManager::GetRun()}}},
        {"command_line", args},
        {"options", table.ToJson()},
        {"scenario",
         {{"rsus", rsus},
          {"bs", ToJson(scenario.bs)},
          {"ego_start", ToJson(scenario.egoPosition)},
          {"ego_velocity", ToJson(scenario.egoVelocity)},
          {"background", background}}},
        {"radio", radio.details},
        {"attributes_file", "ns3_attributes.txt"},
        {"wall_us_at_sim_zero", state.wallUsAtSimZero},
    };
}

void
ScheduleStandaloneMessages(LdmLink& link, const Options& o)
{
    double first = std::max(o.txStart, Simulator::Now().GetSeconds());
    double span = o.duration - 0.5 - first;
    auto count = span > 0 ? static_cast<uint64_t>(std::ceil(span * o.msgRate - 1e-9)) : 0;
    for (uint64_t msgId = 0; msgId < count; ++msgId)
    {
        for (uint32_t sender = 0; sender < link.SenderCount(); ++sender)
        {
            Simulator::ScheduleWithContext(link.Sender(sender)->GetId(),
                                           Seconds(first + msgId / o.msgRate) - Simulator::Now(),
                                           &LdmLink::Transmit,
                                           &link,
                                           msgId,
                                           sender,
                                           o.msgBytes,
                                           o.msgObjects,
                                           int64_t{0});
        }
    }
}

void
ScheduleReplay(LdmLink& link, const Options& o, Ptr<Node> ego)
{
    std::ifstream in(o.replayFile);
    NS_ABORT_MSG_IF(!in, "cannot open replayFile " << o.replayFile);
    std::string line;
    uint64_t lineNo = 0;
    while (std::getline(in, line))
    {
        ++lineNo;
        if (line.empty() || line[0] == '#')
        {
            continue;
        }
        std::istringstream fields(line);
        double at = 0;
        fields >> at;
        std::string rest;
        std::getline(fields >> std::ws, rest);
        std::string error;
        auto c = ParseControlLine(rest, error);
        NS_ABORT_MSG_IF(!c, o.replayFile << ":" << lineNo << ": " << error);
        Time delay = Max(Seconds(at) - Simulator::Now(), Time(0));
        if (c->type == ControlCommand::Type::Tx)
        {
            NS_ABORT_MSG_IF(c->sender >= link.SenderCount(),
                            o.replayFile << ":" << lineNo << ": no sender " << c->sender);
            Simulator::ScheduleWithContext(link.Sender(c->sender)->GetId(),
                                           delay,
                                           &LdmLink::Transmit,
                                           &link,
                                           c->msgId,
                                           c->sender,
                                           c->bytes,
                                           c->nObjects,
                                           int64_t{0});
        }
        else if (c->type == ControlCommand::Type::Pos)
        {
            Simulator::ScheduleWithContext(ego->GetId(),
                                           delay,
                                           &LdmLink::SetEgoKinematics,
                                           &link,
                                           c->position,
                                           Vector(c->velocity.x, c->velocity.y, 0.0));
        }
        else
        {
            NS_ABORT_MSG(o.replayFile << ":" << lineNo << ": only TX and POS can be replayed");
        }
    }
}

}

int
main(int argc, char* argv[])
{
    Options o;
    CommandLine cmd(__FILE__);
    cmd.Usage("Radio link between the SIM-LDM RSU and the ego vehicle (ns3_sim/README.md).");
    OptionTable table(cmd, o);
    std::vector<std::string> args = ExpandConfigFile(argc, argv);
    SetWifi80211pDefaults();
    SetCellDefaults();
    cmd.Parse(args);

    NS_ABORT_MSG_IF(o.mode != "bridge" && o.mode != "standalone" && o.mode != "replay",
                    "unknown mode " << o.mode);
    NS_ABORT_MSG_IF(o.tech != "wifi" && !o.IsCell(), "unknown tech " << o.tech);
    bool realtime = o.IsBridge() || o.realtime;
    if (realtime)
    {
        GlobalValue::Bind("SimulatorImplementationType", StringValue("ns3::RealtimeSimulatorImpl"));
        Config::SetDefault("ns3::RealtimeSimulatorImpl::SynchronizationMode",
                           StringValue("BestEffort"));
    }
    std::filesystem::create_directories(o.outDir);

    RunState state;
    state.runId = o.runId;
    Scenario scenario = MakeScenario(o);
    RadioSetup radio = o.tech == "nr"    ? BuildNr(o, scenario)
                       : o.tech == "lte" ? BuildLte(o, scenario)
                                         : BuildWifi80211p(o, scenario);
    LdmLink link({radio.senders, radio.ego, radio.anchors, radio.destination, radio.broadcast},
                 o.segmentBytes,
                 o.outDir);
    if (o.rsuTxJitterMs > 0)
    {
        auto draw = CreateObject<UniformRandomVariable>();
        draw->SetStream(kTxJitterStream);
        link.SetTxJitter(MicroSeconds(std::llround(o.rsuTxJitterMs * 1000)), draw);
    }

    std::unique_ptr<ControlChannel> control;
    if (o.IsBridge())
    {
        control = std::make_unique<ControlChannel>(o.controlPort);
        link.SetDeliveredCallback([&control](uint64_t msgId, uint32_t sender, int64_t airUs, uint32_t nSeg) {
            std::ostringstream line;
            line << "RX " << msgId << " " << sender << " " << airUs << " " << nSeg;
            control->Reply(line.str());
        });
    }
    std::unique_ptr<LagMonitor> lag;
    if (realtime)
    {
        lag = std::make_unique<LagMonitor>(
            MilliSeconds(o.lagProbeMs),
            MilliSeconds(o.statPeriodMs),
            o.outDir,
            [&control](int64_t simUs, int64_t maxUs, int64_t p99Us, uint32_t nProbe) {
                if (control)
                {
                    std::ostringstream line;
                    line << "STAT " << simUs << " " << maxUs << " " << p99Us << " " << nProbe;
                    control->Reply(line.str());
                }
            });
    }

    auto replyReady = [&]() {
        std::ostringstream line;
        line << "READY " << Simulator::Now().GetMicroSeconds() << " " << o.tech;
        control->Reply(line.str());
    };
    auto onReady = [&]() {
        state.ready = true;
        state.readySimUs = Simulator::Now().GetMicroSeconds();
        if (o.IsReplay())
        {
            ScheduleReplay(link, o, radio.ego);
        }
        else if (!o.IsBridge())
        {
            ScheduleStandaloneMessages(link, o);
        }
        else if (state.helloReceived)
        {
            replyReady();
        }
    };
    if (radio.whenReady)
    {
        radio.whenReady(onReady);
    }
    else
    {
        Simulator::Schedule(Seconds(0), onReady);
    }

    SaveAttributes(o.outDir + "/ns3_attributes.txt");
    WriteJson(o.outDir + "/ns3_config.json", MakeConfig(o, table, args, scenario, radio, state));

    Simulator::Schedule(Seconds(0), [&state]() { state.wallUsAtSimZero = WallMicros(); });
    if (lag)
    {
        lag->Start();
    }
    if (o.IsBridge())
    {
        uint32_t egoId = radio.ego->GetId();
        auto onCommand = [&, egoId](const ControlCommand& c) {
            using Type = ControlCommand::Type;
            switch (c.type)
            {
            case Type::Hello:
                Simulator::ScheduleWithContext(Simulator::NO_CONTEXT, Time(0), [&, c]() {
                    if (c.version != kProtocolVersion)
                    {
                        std::cerr << "sim-ldm-link: HELLO with protocol version " << c.version
                                  << ", this program speaks " << kProtocolVersion
                                  << "; no READY" << std::endl;
                        return;
                    }
                    control->SetClient(c.from);
                    state.runId = c.runId;
                    state.helloReceived = true;
                    if (state.ready)
                    {
                        replyReady();
                    }
                });
                break;
            case Type::Tx:
                if (c.sender >= link.SenderCount())
                {
                    std::cerr << "sim-ldm-link: TX " << c.msgId << " from unknown sender "
                              << c.sender << std::endl;
                    break;
                }
                Simulator::ScheduleWithContext(link.Sender(c.sender)->GetId(),
                                               Time(0),
                                               &LdmLink::Transmit,
                                               &link,
                                               c.msgId,
                                               c.sender,
                                               c.bytes,
                                               c.nObjects,
                                               c.recvWallUs);
                break;
            case Type::Pos:
                if (c.node != "ego")
                {
                    std::cerr << "sim-ldm-link: POS for unknown node " << c.node << std::endl;
                    break;
                }
                Simulator::ScheduleWithContext(egoId,
                                               Time(0),
                                               &LdmLink::SetEgoKinematics,
                                               &link,
                                               c.position,
                                               Vector(c.velocity.x, c.velocity.y, 0.0));
                break;
            case Type::Ping:
                Simulator::ScheduleWithContext(Simulator::NO_CONTEXT, Time(0), [&, c]() {
                    std::ostringstream line;
                    line << "PONG " << c.pingWallUs << " " << Simulator::Now().GetMicroSeconds();
                    control->ReplyTo(c.from, line.str());
                });
                break;
            case Type::Stop:
                Simulator::ScheduleWithContext(Simulator::NO_CONTEXT, Time(0), [&state]() {
                    state.stopReason = "STOP";
                    Simulator::Stop();
                });
                break;
            }
        };
        auto onSignal = [&state]() {
            Simulator::ScheduleWithContext(Simulator::NO_CONTEXT, Time(0), [&state]() {
                state.stopReason = "signal";
                Simulator::Stop();
            });
        };
        control->Start(onCommand, onSignal);
        Simulator::Stop(Seconds(o.maxDuration));
        std::cout << "sim-ldm-link: listening on 127.0.0.1:" << o.controlPort << std::endl;
    }
    else
    {
        Simulator::Stop(Seconds(o.duration));
    }

    auto wallStart = std::chrono::steady_clock::now();
    Simulator::Run();
    double wallSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    if (control)
    {
        control->Stop();
    }
    if (state.stopReason.empty())
    {
        state.stopReason = o.IsBridge() ? "maxDuration" : "duration";
    }

    link.Close();
    nlohmann::json summary = {
        {"run_id", state.runId},
        {"mode", o.mode},
        {"tech", o.tech},
        {"realtime", realtime},
        {"stop_reason", state.stopReason},
        {"hello_received", state.helloReceived},
        {"ready_sim_us", state.readySimUs},
        {"sim_s", Simulator::Now().GetSeconds()},
        {"wall_s", wallSeconds},
        {"link", link.Summary()},
        {"radio", radio.summary ? radio.summary() : nlohmann::json(nullptr)},
        {"lag", lag ? lag->Summary(Seconds(o.lagWarmup)) : nlohmann::json(nullptr)},
    };
    if (lag)
    {
        lag->Close();
    }
    WriteJson(o.outDir + "/ns3_summary.json", summary);
    WriteJson(o.outDir + "/ns3_config.json", MakeConfig(o, table, args, scenario, radio, state));
    std::cout << "sim-ldm-link: " << summary.dump() << std::endl;

    Simulator::Destroy();
    return 0;
}
