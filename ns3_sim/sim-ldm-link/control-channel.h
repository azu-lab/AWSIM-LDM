#ifndef SIM_LDM_LINK_CONTROL_CHANNEL_H
#define SIM_LDM_LINK_CONTROL_CHANNEL_H

#include "ns3/vector.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <string>
#include <thread>

namespace simldm
{

constexpr uint32_t kProtocolVersion = 2;

int64_t WallMicros();

struct ControlCommand
{
    enum class Type
    {
        Hello,
        Tx,
        Pos,
        Ping,
        Stop,
    };

    Type type{Type::Stop};
    std::string runId;
    uint32_t version{0};
    uint64_t msgId{0};
    uint32_t sender{0};
    uint32_t bytes{0};
    uint32_t nObjects{0};
    std::string node;
    ns3::Vector position;
    ns3::Vector velocity;
    int64_t pingWallUs{0};
    int64_t recvWallUs{0};
    sockaddr_in from{};
};

std::optional<ControlCommand> ParseControlLine(const std::string& line, std::string& error);

class ControlChannel
{
  public:
    using CommandCallback = std::function<void(const ControlCommand&)>;

    explicit ControlChannel(uint16_t port);
    ~ControlChannel();

    ControlChannel(const ControlChannel&) = delete;
    ControlChannel& operator=(const ControlChannel&) = delete;

    void Start(CommandCallback onCommand, std::function<void()> onSignal);
    void Stop();

    void SetClient(const sockaddr_in& address);
    void Reply(const std::string& line);
    void ReplyTo(const sockaddr_in& address, const std::string& line);

  private:
    void ReadLoop();

    int m_fd{-1};
    std::thread m_reader;
    std::atomic<bool> m_exit{false};
    CommandCallback m_onCommand;
    std::function<void()> m_onSignal;
    std::mutex m_clientMutex;
    sockaddr_in m_client{};
    bool m_clientKnown{false};
};

}

#endif
