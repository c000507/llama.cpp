#include "chat.h"
#include "utils.hpp"

#include "arg.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-numa.h"

#include <csignal>
#include <atomic>
#include <thread>
#include <iostream>

static std::atomic<bool> interrupted(false);

void signal_handler(int) {
    interrupted = true;
}

int main(int argc, char ** argv) {
    // Parse command-line arguments
    std::string host = "localhost";
    int port = 8080;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--host") {
            if (++i >= argc) {
                std::cerr << "error: missing host argument" << std::endl;
                return 1;
            }
            host = argv[i];
        } else if (arg == "--port") {
            if (++i >= argc) {
                std::cerr << "error: missing port argument" << std::endl;
                return 1;
            }
            port = std::stoi(argv[i]);
        }
    }

    // Set up signal handlers
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    // Create HTTP server
    httplib::Server svr;

    // Add simple test endpoint
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("Hello, World!", "text/plain");
    });

    // Start server in a separate thread
    std::thread server_thread([&]() {
        std::cout << "Server running at http://" << host << ":" << port << std::endl;
        if (!svr.listen(host.c_str(), port)) {
            std::cerr << "Failed to start server" << std::endl;
            interrupted = true;
        }
    });

    // Wait for interrupt signal
    while (!interrupted) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // Stop server and wait for thread
    svr.stop();
    server_thread.join();

    std::cout << "Server stopped" << std::endl;
    return 0;
}
