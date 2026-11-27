#include "control-channel.h"

#include "ns3/abort.h"

#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace simldm
{

namespace
{

std::atomic<bool> g_signalled{false};

void
OnTerminationSignal(int)
{
    g_signalled = true;
}

template <typename... Fields>
bool
ReadExactly(std::istringstream& in, Fields&... fields)
{
    if constexpr (sizeof...(fields) > 0)
    {
        (in >> ... >> fields);
    }
    if (in.fail())
    {
        return false;
    }
    std::string extra;
    return !(in >> extra);
}

}

int64_t
WallMicros()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::optional<ControlCommand>
ParseControlLine(const std::string& line, std::string& error)
{
    std::istringstream in(line);
    std::string keyword;
    in >> keyword;
    ControlCommand c;
    bool ok = false;
    if (keyword == "HELLO")
    {
        c.type = ControlCommand::Type::Hello;
        ok = ReadExactly(in, c.runId, c.version);
    }
    else if (keyword == "TX")
    {
        c.type = ControlCommand::Type::Tx;
        ok = ReadExactly(in, c.msgId, c.sender, c.bytes, c.nObjects) && c.bytes > 0;
    }
    else if (keyword == "POS")
    {
        c.type = ControlCommand::Type::Pos;
        ok = ReadExactly(in,
                         c.node,
                         c.position.x,
                         c.position.y,
                         c.position.z,
                         c.velocity.x,
                         c.velocity.y);
    }
    else if (keyword == "PING")
    {
        c.type = ControlCommand::Type::Ping;
        ok = ReadExactly(in, c.pingWallUs);
    }
    else if (keyword == "STOP")
    {
        c.type = ControlCommand::Type::Stop;
        ok = ReadExactly(in);
    }
    if (!ok)
    {
        error = "cannot parse \"" + line + "\"";
        return std::nullopt;
    }
    return c;
}

ControlChannel::ControlChannel(uint16_t port)
{
    m_fd = socket(AF_INET, SOCK_DGRAM, 0);
    NS_ABORT_MSG_IF(m_fd < 0, "socket() failed");
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    NS_ABORT_MSG_IF(bind(m_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0,
                    "bind() failed on 127.0.0.1:" << port << " (another sim-ldm-link running?)");
}

ControlChannel::~ControlChannel()
{
    Stop();
    if (m_fd >= 0)
    {
        close(m_fd);
    }
}

void
ControlChannel::Start(CommandCallback onCommand, std::function<void()> onSignal)
{
    m_onCommand = std::move(onCommand);
    m_onSignal = std::move(onSignal);
    std::signal(SIGINT, &OnTerminationSignal);
    std::signal(SIGTERM, &OnTerminationSignal);
    m_reader = std::thread(&ControlChannel::ReadLoop, this);
}

void
ControlChannel::Stop()
{
    m_exit = true;
    if (m_reader.joinable())
    {
        m_reader.join();
    }
}

void
ControlChannel::SetClient(const sockaddr_in& address)
{
    std::lock_guard lock{m_clientMutex};
    m_client = address;
    m_clientKnown = true;
}

void
ControlChannel::Reply(const std::string& line)
{
    sockaddr_in client{};
    {
        std::lock_guard lock{m_clientMutex};
        if (!m_clientKnown)
        {
            return;
        }
        client = m_client;
    }
    ReplyTo(client, line);
}

void
ControlChannel::ReplyTo(const sockaddr_in& address, const std::string& line)
{
    sendto(m_fd,
           line.data(),
           line.size(),
           0,
           reinterpret_cast<const sockaddr*>(&address),
           sizeof(address));
}

void
ControlChannel::ReadLoop()
{
    bool signalHandled = false;
    char buffer[1024];
    while (!m_exit)
    {
        if (g_signalled && !signalHandled)
        {
            signalHandled = true;
            m_onSignal();
        }
        pollfd waitForData{m_fd, POLLIN, 0};
        if (poll(&waitForData, 1, 100) <= 0)
        {
            continue;
        }
        sockaddr_in sender{};
        socklen_t senderLength = sizeof(sender);
        ssize_t length = recvfrom(m_fd,
                                  buffer,
                                  sizeof(buffer),
                                  0,
                                  reinterpret_cast<sockaddr*>(&sender),
                                  &senderLength);
        if (length <= 0)
        {
            continue;
        }
        int64_t recvWallUs = WallMicros();
        std::string error;
        auto command = ParseControlLine(std::string(buffer, length), error);
        if (!command)
        {
            std::cerr << "sim-ldm-link: " << error << std::endl;
            continue;
        }
        command->recvWallUs = recvWallUs;
        command->from = sender;
        m_onCommand(*command);
    }
}

}
