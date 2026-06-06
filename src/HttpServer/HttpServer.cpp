#include "HttpServer.hpp"
#include <iostream>
#include <sstream>
#include <vector>
#include <cstring>

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #define closeSocket closesocket
  using SocketType = SOCKET;
  using SockLenType = int;
#else
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <unistd.h>
  #include <arpa/inet.h>
  #define closeSocket close
  using SocketType = int;
  using SockLenType = socklen_t;
  #define INVALID_SOCKET -1
  #define SOCKET_ERROR -1
#endif

HttpServer::HttpServer(int port) : m_port(port), m_running(false), m_listenSocket(INVALID_SOCKET) {}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::initSocket() {
#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        std::cerr << "[HttpServer] WSAStartup fallito.\n";
        return false;
    }
#endif

    m_listenSocket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (m_listenSocket == INVALID_SOCKET) {
        std::cerr << "[HttpServer] Impossibile creare il socket.\n";
        return false;
    }

    // Abilita il riutilizzo dell'indirizzo/porta per evitare errori se si riavvia velocemente il server
    int opt = 1;
    setsockopt(m_listenSocket, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(m_port);

    if (bind(m_listenSocket, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        std::cerr << "[HttpServer] Bind fallito sulla porta " << m_port << ". Controlla che non sia già in uso.\n";
        closeSocket(m_listenSocket);
        m_listenSocket = INVALID_SOCKET;
        return false;
    }

    if (listen(m_listenSocket, SOMAXCONN) == SOCKET_ERROR) {
        std::cerr << "[HttpServer] Listen fallito.\n";
        closeSocket(m_listenSocket);
        m_listenSocket = INVALID_SOCKET;
        return false;
    }

    return true;
}

void HttpServer::cleanupSocket() {
    if (m_listenSocket != INVALID_SOCKET) {
        closeSocket(m_listenSocket);
        m_listenSocket = INVALID_SOCKET;
    }
#ifdef _WIN32
    WSACleanup();
#endif
}

void HttpServer::stop() {
    m_running = false;
    cleanupSocket();
}

void HttpServer::start(Handler handler) {
    if (!initSocket()) {
        return;
    }

    m_running = true;
    std::cout << "[HttpServer] In ascolto sulla porta " << m_port << "...\n";

    while (m_running) {
        sockaddr_in clientAddr;
        SockLenType clientLen = sizeof(clientAddr);
        SocketType clientSocket = accept(m_listenSocket, (sockaddr*)&clientAddr, &clientLen);

        if (clientSocket == INVALID_SOCKET) {
            if (!m_running) break;
            std::cerr << "[HttpServer] Errore in accept.\n";
            continue;
        }

        // Legge l'header HTTP per determinare la lunghezza del body
        std::string requestData;
        char buffer[2048];
        int bytesRead = 0;
        size_t headerEnd = std::string::npos;

        while (m_running) {
            bytesRead = recv(clientSocket, buffer, sizeof(buffer) - 1, 0);
            if (bytesRead <= 0) break;
            buffer[bytesRead] = '\0';
            requestData.append(buffer, bytesRead);

            headerEnd = requestData.find("\r\n\r\n");
            if (headerEnd != std::string::npos) break;
        }

        if (headerEnd == std::string::npos) {
            closeSocket(clientSocket);
            continue;
        }

        std::string headersPart = requestData.substr(0, headerEnd);
        std::string bodyPart = requestData.substr(headerEnd + 4);

        // Estrazione di metodo e path
        std::string method, path;
        size_t firstSpace = headersPart.find(' ');
        if (firstSpace != std::string::npos) {
            method = headersPart.substr(0, firstSpace);
            size_t secondSpace = headersPart.find(' ', firstSpace + 1);
            if (secondSpace != std::string::npos) {
                path = headersPart.substr(firstSpace + 1, secondSpace - firstSpace - 1);
            }
        }

        // Lettura di Content-Length
        size_t contentLength = 0;
        size_t clPos = headersPart.find("Content-Length:");
        if (clPos != std::string::npos) {
            size_t valStart = clPos + 15;
            size_t valEnd = headersPart.find("\r\n", valStart);
            if (valEnd != std::string::npos) {
                std::string valStr = headersPart.substr(valStart, valEnd - valStart);
                // Trim degli spazi
                size_t firstNonSpace = valStr.find_first_not_of(" \t");
                if (firstNonSpace != std::string::npos) {
                    valStr = valStr.substr(firstNonSpace);
                }
                try {
                    contentLength = std::stoul(valStr);
                } catch (...) {
                    contentLength = 0;
                }
            }
        }

        // Continua a leggere il body se non è completo
        while (bodyPart.size() < contentLength && m_running) {
            bytesRead = recv(clientSocket, buffer, sizeof(buffer) - 1, 0);
            if (bytesRead <= 0) break;
            buffer[bytesRead] = '\0';
            bodyPart.append(buffer, bytesRead);
        }

        // Risposta HTTP
        std::string response;
        if (method == "OPTIONS") {
            // Gestione del preflight CORS (richiesto da Angular HttpClient per le chiamate cross-origin)
            response = "HTTP/1.1 204 No Content\r\n"
                       "Access-Control-Allow-Origin: *\r\n"
                       "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n"
                       "Access-Control-Allow-Headers: Content-Type\r\n"
                       "Connection: close\r\n\r\n";
        } else if (method == "POST" && path == "/classify") {
            std::string responseBody;
            std::string contentType = "application/json";
            
            // Invoca il callback di inferenza
            handler(bodyPart, responseBody, contentType);

            response = "HTTP/1.1 200 OK\r\n"
                       "Content-Type: " + contentType + "\r\n"
                       "Access-Control-Allow-Origin: *\r\n"
                       "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n"
                       "Access-Control-Allow-Headers: Content-Type\r\n"
                       "Content-Length: " + std::to_string(responseBody.size()) + "\r\n"
                       "Connection: close\r\n\r\n" + responseBody;
        } else {
            // Qualsiasi altra risorsa restituisce 404
            std::string errorBody = "{\"error\": \"Risorsa non trovata. Endpoint valido: POST /classify\"}";
            response = "HTTP/1.1 404 Not Found\r\n"
                       "Content-Type: application/json\r\n"
                       "Access-Control-Allow-Origin: *\r\n"
                       "Content-Length: " + std::to_string(errorBody.size()) + "\r\n"
                       "Connection: close\r\n\r\n" + errorBody;
        }

        send(clientSocket, response.c_str(), static_cast<int>(response.size()), 0);
        closeSocket(clientSocket);
    }

    cleanupSocket();
}
