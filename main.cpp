#include <iostream>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <opencv2/opencv_modules.hpp>
#include <string>

using namespace std;
using namespace cv;

const int RUNS = 10;

// Sequential Gaussian Blur
void gaussianBlurSequential(const Mat &input, Mat &output) {

    int height = input.rows;
    int width = input.cols;

    int kernel[5][5] = {{1, 4, 6, 4, 1},
                        {4, 16, 24, 16, 4},
                        {6, 24, 36, 24, 6},
                        {4, 16, 24, 16, 4},
                        {1, 4, 6, 4, 1}};

    output = input.clone();

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            for (int c = 0; c < input.channels(); c++) {

                int sum = 0;

                for (int ky = -2; ky <= 2; ky++) {
                    for (int kx = -2; kx <= 2; kx++) {

                        int pixel = input.at<Vec3b>(y + ky, x + kx)[c];

                        sum += pixel * kernel[ky + 2][kx + 2];
                    }
                }

                output.at<Vec3b>(y, x)[c] = (sum + 128) / 256;
            }
        }
    }
}

// Parallel Gaussian Blur using OpenMP
void gaussianBlurParallel(const Mat &input, Mat &output) {

    int height = input.rows;
    int width = input.cols;

    int kernel[5][5] = {{1, 4, 6, 4, 1},
                        {4, 16, 24, 16, 4},
                        {6, 24, 36, 24, 6},
                        {4, 16, 24, 16, 4},
                        {1, 4, 6, 4, 1}};

    output = input.clone();

#pragma omp parallel for schedule(static)
    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            for (int c = 0; c < input.channels(); c++) {

                int sum = 0;

                for (int ky = -2; ky <= 2; ky++) {
                    for (int kx = -2; kx <= 2; kx++) {

                        int pixel = input.at<Vec3b>(y + ky, x + kx)[c];

                        sum += pixel * kernel[ky + 2][kx + 2];
                    }
                }

                output.at<Vec3b>(y, x)[c] = (sum + 128) / 256;
            }
        }
    }
}

// Benchmark Gaussian Blur
void benchmarkGaussianBlur(const Mat &input) {

    Mat sequentialOutput;
    Mat parallelOutput;

    int threadCounts[] = {1, 2, 4, 8};

    cout << "\n========================================\n";
    cout << "       GAUSSIAN BLUR BENCHMARK\n";
    cout << "========================================\n";

    cout << "Image Size: " << input.cols << " x " << input.rows << endl;
    cout << "Benchmark Iterations: " << RUNS << endl;

    cout << "\nRunning warm-up...\n";

    gaussianBlurSequential(input, sequentialOutput);
    gaussianBlurParallel(input, parallelOutput);

    // Benchmark sequential implementation
    double sequentialTotal = 0;

    for (int i = 0; i < RUNS; i++) {

        double start = omp_get_wtime();

        gaussianBlurSequential(input, sequentialOutput);

        double end = omp_get_wtime();

        sequentialTotal += (end - start);
    }

    double sequentialTime = sequentialTotal / RUNS;

    cout << "\nSequential Average Time: " << sequentialTime * 1000.0 << " ms\n";

    cout << "\n----------------------------------------\n";
    cout << "          PARALLEL RESULTS\n";
    cout << "----------------------------------------\n";

    cout << "Threads\tTime (ms)\tSpeedup\t\tEfficiency\n";

    for (int threads : threadCounts) {

        omp_set_num_threads(threads);

        double parallelTotal = 0;

        for (int i = 0; i < RUNS; i++) {

            double start = omp_get_wtime();

            gaussianBlurParallel(input, parallelOutput);

            double end = omp_get_wtime();

            parallelTotal += (end - start);
        }

        double parallelTime = parallelTotal / RUNS;

        double speedup = sequentialTime / parallelTime;

        double efficiency = (speedup / threads) * 100.0;

        cout << threads << "\t" << parallelTime * 1000.0 << "\t\t" << speedup
             << "x\t\t" << efficiency << "%\n";
    }

    // Verify output correctness
    double difference = norm(sequentialOutput, parallelOutput, NORM_INF);

    cout << "\n----------------------------------------\n";
    cout << "         OUTPUT VERIFICATION\n";
    cout << "----------------------------------------\n";

    if (difference == 0) {
        cout << "Sequential and parallel outputs are identical.\n";
    } else {
        cout << "Warning: Outputs are different!\n";
    }

    cout << "Maximum Pixel Difference: " << difference << endl;

    // Keep the last parallel output available for saving
    cout << "\nBenchmark completed!\n";
}

// Main Application
int main() {

    Mat originalImage;
    Mat processedImage;

    string imagePath;
    string savePath;

    int choice;

    omp_set_dynamic(0);

    while (true) {

        cout << "\n====================================\n";
        cout << "   DIGITAL IMAGE PROCESSING APP\n";
        cout << "====================================\n";
        cout << "1. Load Image\n";
        cout << "2. Apply Sequential Gaussian Blur\n";
        cout << "3. Apply Parallel Gaussian Blur\n";
        cout << "4. Benchmark Sequential vs Parallel\n";
        cout << "5. Save Processed Image\n";
        cout << "6. Exit\n";
        cout << "====================================\n";
        cout << "Enter choice: ";

        if (!(cin >> choice)) {
            cout << "Invalid input. Exiting application.\n";
            break;
        }

        cin.ignore(10000, '\n');

        switch (choice) {

        case 1: {

            cout << "Enter image path: ";
            getline(cin, imagePath);

            // Remove quotation marks if provided
            if (imagePath.size() >= 2 && imagePath.front() == '"' &&
                imagePath.back() == '"') {

                imagePath = imagePath.substr(1, imagePath.size() - 2);
            }

            originalImage = imread(imagePath, IMREAD_COLOR);

            if (originalImage.empty()) {
                cout << "Error: Unable to load image.\n";
            } else {

                processedImage.release();

                cout << "\nImage loaded successfully!\n";
                cout << "Width: " << originalImage.cols << endl;
                cout << "Height: " << originalImage.rows << endl;
                cout << "Channels: " << originalImage.channels() << endl;

                imshow("Original Image", originalImage);
            }

            break;
        }

        case 2: {

            if (originalImage.empty()) {
                cout << "Please load an image first.\n";
                break;
            }

            cout << "Processing image using sequential method...\n";

            double start = omp_get_wtime();

            gaussianBlurSequential(originalImage, processedImage);

            double end = omp_get_wtime();

            double executionTime = (end - start) * 1000.0;

            cout << "\nSequential processing completed!\n";
            cout << "Execution Time: " << executionTime << " ms\n";

            imshow("Sequential Gaussian Blur", processedImage);

            break;
        }

        case 3: {

            if (originalImage.empty()) {
                cout << "Please load an image first.\n";
                break;
            }

            int threads;

            cout << "Enter number of threads: ";
            cin >> threads;

            if (threads < 1) {
                cout << "Invalid number of threads.\n";
                break;
            }

            omp_set_num_threads(threads);

            cout << "Processing image using OpenMP...\n";

            double start = omp_get_wtime();

            gaussianBlurParallel(originalImage, processedImage);

            double end = omp_get_wtime();

            double executionTime = (end - start) * 1000.0;

            cout << "\nParallel processing completed!\n";
            cout << "Threads: " << threads << endl;
            cout << "Execution Time: " << executionTime << " ms\n";

            imshow("Parallel Gaussian Blur", processedImage);

            break;
        }

        case 4: {

            if (originalImage.empty()) {
                cout << "Please load an image first.\n";
                break;
            }

            benchmarkGaussianBlur(originalImage);

            break;
        }

        case 5: {

            if (processedImage.empty()) {
                cout << "No processed image available.\n";
                break;
            }

            cout << "Enter output image path: ";
            getline(cin, savePath);

            if (imwrite(savePath, processedImage)) {
                cout << "Image saved successfully!\n";
            } else {
                cout << "Error: Unable to save image.\n";
            }

            break;
        }

        case 6: {

            cout << "Exiting application...\n";

            destroyAllWindows();

            return 0;
        }

        default:

            cout << "Invalid choice. Please try again.\n";
        }

        waitKey(1);
    }

    destroyAllWindows();

    return 0;
}
