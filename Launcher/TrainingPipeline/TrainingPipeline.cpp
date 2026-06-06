#include "TrainingPipeline.hpp"

#include "Autoencoder.hpp"
#include "FeedForward.hpp"
#include "Trainer.hpp"
#include "LossFunction.hpp"
#include "ModelPaths.hpp"
#include "WeightSerializer.hpp"

#include <iostream>
#include <fstream>
#include <algorithm>    // std::max_element
#include <stdexcept>
#include <thread>
#include <sstream>
#include <limits>
#include "HttpServer.hpp"

// ── Types ─────────────────────────────────────────────────────────────────────

namespace {

using DataPairs = std::vector<std::pair<Eigen::VectorXf, Eigen::VectorXf>>;

// ── Private helpers (translation-unit scope) ──────────────────────────────────

/**
 * Builds an autoencoder-style dataset where the target is identical to the
 * input (reconstruction task).  Returns a new vector; source is not modified.
 */
DataPairs makeReconstructionPairs(const DataPairs& source)
{
    DataPairs result;
    result.reserve(source.size());
    for (const auto& [image, _] : source)
        result.push_back({image, image});
    return result;
}

/**
 * Encodes every sample in source through the encoder layer of ae, preserving
 * the original label.  Returns a new vector; source is not modified.
 */
DataPairs buildEncodedPairs(Autoencoder& ae, const DataPairs& source)
{
    DataPairs result;
    result.reserve(source.size());
    for (const auto& [input, label] : source)
        result.push_back({ae.getEncoding(input), label});
    return result;
}

/**
 * Calculate the reconstruction error of the autoencoder on the test set.
 */
float computeReconstructionMSE(Autoencoder& ae, const DataPairs& testSet)
{
    float totalError = 0.0f;
    for (const auto& [input, _] : testSet) {
        // ae.forward() performs a full encode-decode pass, returning the reconstructed input.
        Eigen::VectorXf reconstructed = ae.forward(input); 
        totalError += (input - reconstructed).squaredNorm() / static_cast<float>(input.size());
    }
    return totalError / static_cast<float>(testSet.size());
}

/**
 * Computes classification accuracy (%) over a set of (encoded_input, one-hot_label)
 * pairs by argmax comparison.
 */
float computeAccuracy(FeedForward& classifier, const DataPairs& testSet)
{
    int correct = 0;
    for (const auto& [input, target] : testSet) {
        const Eigen::VectorXf output = classifier.forward(input);

        const int predicted = static_cast<int>(
            std::distance(output.data(),
                          std::max_element(output.data(), output.data() + output.size())));
        const int actual = static_cast<int>(
            std::distance(target.data(),
                          std::max_element(target.data(), target.data() + target.size())));

        if (predicted == actual) ++correct;
    }
    return static_cast<float>(correct) / static_cast<float>(testSet.size()) * 100.0f;
}

/**
 * Writes accuracy to the result file and also prints it.
 * Throws std::runtime_error if the file cannot be opened.
 */
void saveTestResults(int h, float reconstructionError, float accuracy)
{
    const std::string path = ModelPaths::testResults(h);
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open())
        throw std::runtime_error("TrainingPipeline::saveTestResults – cannot write: " + path);

    out << "h = " << h << "\n"
        << "Reconstruction Error (Test): " << reconstructionError << "\n"
        << "Classification Accuracy: " << accuracy << "%\n";

    std::cout << "[h=" << h << "] Reconstruction Error: " << reconstructionError << "\n"
              << "[h=" << h << "] Test Accuracy: " << accuracy << "%\n"
              << "→ saved to: " << path << "\n";
}

/**
 * Validates that the weight file for a given tag exists and is non-empty.
 * Throws std::runtime_error with a descriptive message on failure.
 */
void requireWeightFile(const std::string& path, const std::string& modelTag)
{
    if (!WeightSerializer::fileExistsAndNotEmpty(path))
        throw std::runtime_error(
            "Missing prerequisite: the weight file for " + modelTag + " is absent or empty.\n"
            "  Expected path: " + path + "\n"
            "  Run the corresponding training step first.");
}

/**
 * Helper to parse a flat float array from a simple JSON like {"pixels": [0, 0.1, ...]}
 */
std::vector<float> parseJsonPixels(const std::string& body)
{
    std::vector<float> pixels;
    size_t pos = body.find("[");
    if (pos == std::string::npos) return pixels;
    size_t endPos = body.find("]", pos);
    if (endPos == std::string::npos) return pixels;

    std::string arrayStr = body.substr(pos + 1, endPos - pos - 1);
    std::stringstream ss(arrayStr);
    std::string val;
    while (std::getline(ss, val, ',')) {
        size_t start = val.find_first_not_of(" \t\r\n\"");
        if (start != std::string::npos) {
            size_t end = val.find_last_not_of(" \t\r\n\"");
            val = val.substr(start, end - start + 1);
        }
        if (!val.empty()) {
            try {
                pixels.push_back(std::stof(val));
            } catch (...) {
                // Ignore invalid tokens
            }
        }
    }
    return pixels;
}

} // anonymous namespace

// ── Public pipeline implementations ──────────────────────────────────────────

namespace TrainingPipeline {

void trainAutoencoder(int h, const Dataset& dataset)
{
    std::cout << "\n[h=" << h << "] ════ Starting Autoencoder Training ════\n";

    const DataPairs& trainSet = dataset.getTrainingSet();
    const DataPairs& validSet = dataset.getValidationSet();

    if (trainSet.empty())
        throw std::runtime_error("trainAutoencoder: the training set is empty.");

    const DataPairs aeTrainSet = makeReconstructionPairs(trainSet);
    const DataPairs aeValidSet = makeReconstructionPairs(validSet);

    const size_t inputSize = static_cast<size_t>(trainSet[0].first.size());
    Autoencoder autoencoder(inputSize, static_cast<size_t>(h));

    Trainer trainer(
        /*maxEpochs=*/  100,
        /*patience=*/   10,
        autoencoder,
        LossFunction::BinaryCrossEntropy,
        aeTrainSet,
        aeValidSet
    );
    trainer.train();

    const std::string weightsPath = ModelPaths::autoencoderWeights(h);
    WeightSerializer::save(autoencoder, weightsPath);
    std::cout << "[h=" << h << "] Autoencoder weights saved to: " << weightsPath << "\n";
}

// ─────────────────────────────────────────────────────────────────────────────

void trainFeedforward(int h, const Dataset& dataset)
{
    std::cout << "\n[h=" << h << "] ════ Starting FeedForward Training ════\n";

    const std::string aeWeightsPath = ModelPaths::autoencoderWeights(h);
    requireWeightFile(aeWeightsPath, "Autoencoder (h=" + std::to_string(h) + ")");

    const DataPairs& trainSet = dataset.getTrainingSet();
    const DataPairs& validSet = dataset.getValidationSet();

    if (trainSet.empty())
        throw std::runtime_error("trainFeedforward: the training set is empty.");

    // Load the already-trained encoder
    const size_t inputSize = static_cast<size_t>(trainSet[0].first.size());
    Autoencoder autoencoder(inputSize, static_cast<size_t>(h));
    WeightSerializer::load(autoencoder, aeWeightsPath);
    std::cout << "[h=" << h << "] Autoencoder weights loaded from: " << aeWeightsPath << "\n";

    // Encode the dataset once; reuse for all training epochs
    const DataPairs encodedTrain = buildEncodedPairs(autoencoder, trainSet);
    const DataPairs encodedValid = buildEncodedPairs(autoencoder, validSet);

    FeedForward classifier(static_cast<size_t>(h), 256, 10);

    Trainer trainer(
        /*maxEpochs=*/  200,
        /*patience=*/   20,
        classifier,
        LossFunction::CategoricalCrossEntropy,
        encodedTrain,
        encodedValid
    );
    trainer.train();

    const std::string ffWeightsPath = ModelPaths::feedforwardWeights(h);
    WeightSerializer::save(classifier, ffWeightsPath);
    std::cout << "[h=" << h << "] FeedForward weights saved to: " << ffWeightsPath << "\n";
}

// ─────────────────────────────────────────────────────────────────────────────

void trainFull(int h, const Dataset& dataset)
{
    trainAutoencoder(h, dataset);
    trainFeedforward(h, dataset);
}

// ─────────────────────────────────────────────────────────────────────────────

void runTest(int h, const Dataset& dataset)
{
    std::cout << "\n[h=" << h << "] ════ Running Test Set Evaluation ════\n";

    const std::string aeWeightsPath = ModelPaths::autoencoderWeights(h);
    const std::string ffWeightsPath = ModelPaths::feedforwardWeights(h);

    requireWeightFile(aeWeightsPath, "Autoencoder (h=" + std::to_string(h) + ")");
    requireWeightFile(ffWeightsPath, "FeedForward (h=" + std::to_string(h) + ")");

    const DataPairs& trainSet = dataset.getTrainingSet();  // used for inputSize
    const DataPairs& testSet  = dataset.getTestSet();

    if (trainSet.empty() || testSet.empty())
        throw std::runtime_error("runTest: training set or test set is empty.");

    // Reconstruct and load both models
    const size_t inputSize = static_cast<size_t>(trainSet[0].first.size());

    Autoencoder autoencoder(inputSize, static_cast<size_t>(h));
    WeightSerializer::load(autoencoder, aeWeightsPath);
    std::cout << "[h=" << h << "] Autoencoder weights loaded from: " << aeWeightsPath << "\n";

    FeedForward classifier(static_cast<size_t>(h), 256, 10);
    WeightSerializer::load(classifier, ffWeightsPath);
    std::cout << "[h=" << h << "] FeedForward weights loaded from: " << ffWeightsPath << "\n";

    const float reconErr = computeReconstructionMSE(autoencoder, testSet);

    // Encode test set through the loaded autoencoder
    const DataPairs encodedTest = buildEncodedPairs(autoencoder, testSet);

    const float accuracy = computeAccuracy(classifier, encodedTest);
    saveTestResults(h, reconErr, accuracy);
}

// ─────────────────────────────────────────────────────────────────────────────

void startServer(const Dataset& dataset)
{
    std::cout << "\n[h=125] ════ Starting Inference Server ════\n";

    const int h = 125;
    const std::string aeWeightsPath = ModelPaths::autoencoderWeights(h);
    const std::string ffWeightsPath = ModelPaths::feedforwardWeights(h);

    requireWeightFile(aeWeightsPath, "Autoencoder (h=" + std::to_string(h) + ")");
    requireWeightFile(ffWeightsPath, "FeedForward (h=" + std::to_string(h) + ")");

    const DataPairs& trainSet = dataset.getTrainingSet();
    if (trainSet.empty())
        throw std::runtime_error("startServer: the training set is empty.");

    const size_t inputSize = static_cast<size_t>(trainSet[0].first.size());

    Autoencoder autoencoder(inputSize, static_cast<size_t>(h));
    WeightSerializer::load(autoencoder, aeWeightsPath);
    std::cout << "[h=" << h << "] Autoencoder weights loaded from: " << aeWeightsPath << "\n";

    FeedForward classifier(static_cast<size_t>(h), 256, 10);
    WeightSerializer::load(classifier, ffWeightsPath);
    std::cout << "[h=" << h << "] FeedForward weights loaded from: " << ffWeightsPath << "\n";

    HttpServer server(8080);

    // Run the server in a background thread so the main thread can listen for a stop signal.
    std::thread serverThread([&server, &autoencoder, &classifier]() {
        try {
            server.start([&autoencoder, &classifier](const std::string& reqBody, std::string& resBody, std::string& contentType) {
                contentType = "application/json";
                std::vector<float> pixels = parseJsonPixels(reqBody);

                if (pixels.size() != 784) {
                    resBody = "{\"error\":\"Pixel array must be exactly 784 elements. Received: " + std::to_string(pixels.size()) + "\"}";
                    return;
                }

                // Load pixel values into an Eigen vector
                Eigen::VectorXf input(784);
                for (size_t i = 0; i < 784; ++i) {
                    input(i) = pixels[i];
                }

                // Step 1: Extract latent features via the Autoencoder encoder (h=125)
                Eigen::VectorXf z = autoencoder.getEncoding(input);

                // Step 2: FeedForward classification (Softmax output)
                Eigen::VectorXf output = classifier.forward(z);

                // Find the predicted digit (index of the maximum Softmax probability)
                int predictedDigit = 0;
                float maxProb = output(0);
                for (int i = 1; i < 10; ++i) {
                    if (output(i) > maxProb) {
                        maxProb = output(i);
                        predictedDigit = i;
                    }
                }

                // Build the JSON response
                std::stringstream ss;
                ss << "{\"digit\":" << predictedDigit << ",\"probabilities\":[";
                for (int i = 0; i < 10; ++i) {
                    ss << output(i);
                    if (i < 9) ss << ",";
                }
                ss << "]}";
                resBody = ss.str();
            });
        } catch (const std::exception& e) {
            std::cerr << "[HttpServer Thread] Critical server error: " << e.what() << "\n";
        }
    });

    std::cout << "\n┌─────────────────────────────────────────────────────────┐\n"
              << "│              INFERENCE SERVER RUNNING                   │\n"
              << "├─────────────────────────────────────────────────────────┤\n"
              << "│  Endpoint: POST http://localhost:8080/classify          │\n"
              << "│  Press [ENTER] in this console to stop the server      │\n"
              << "└─────────────────────────────────────────────────────────┘\n\n";

    // Flush any leftover newline from the input buffer and wait for the user to press Enter.
    std::cin.clear();
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::cin.get();

    std::cout << "[HttpServer] Shutting down server...\n";
    server.stop();
    
    if (serverThread.joinable()) {
        serverThread.join();
    }
    std::cout << "[HttpServer] Server stopped successfully.\n";
}

} // namespace TrainingPipeline
