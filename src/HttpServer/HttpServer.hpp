#pragma once

#include <string>
#include <functional>

/**
 * A lightweight, cross-platform HTTP server.
 * Natively supports Winsock on Windows and POSIX sockets on Linux/Unix.
 */
class HttpServer {
public:
    // Callback function type to handle incoming requests.
    // Takes the raw request body as input, and writes the response body and content type.
    using Handler = std::function<void(const std::string& requestBody, std::string& responseBody, std::string& contentType)>;

    /**
     * Constructs the server to listen on the specified port.
     */
    HttpServer(int port);

    /**
     * Destructor: ensures the server is shut down and socket resources are cleaned up.
     */
    ~HttpServer();

    /**
     * Starts the HTTP server. This call is blocking and runs the main request-response accept loop.
     * Call stop() from another thread to break the loop and shut down.
     */
    void start(Handler handler);

    /**
     * Signals the server to stop accepting connections and shuts down the listening socket.
     */
    void stop();

private:
    int m_port;
    volatile bool m_running;

#ifdef _WIN32
    // Windows socket handles are unsigned pointers (SOCKET)
    unsigned long long m_listenSocket;
#else
    // POSIX sockets are file descriptors (int)
    int m_listenSocket;
#endif

    /**
     * Initializes platform-specific socket subsystems (e.g., Winsock) and binds the listening socket.
     * Returns true on success, false on failure.
     */
    bool initSocket();

    /**
     * Closes the listening socket and cleans up platform resources.
     */
    void cleanupSocket();
};
