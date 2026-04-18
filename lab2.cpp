#include <iostream>
#include <fstream>
#include <chrono>
#include <vector>
#include <string>
#include <omp.h>

using namespace std;
using namespace chrono;

bool readMatrix(const string& filename, vector<vector<double>>& matrix, int expectedSize) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: cannot open file " << filename << endl;
        return false;
    }

    int n;
    file >> n;
    if (n != expectedSize) {
        cerr << "Error: matrix size mismatch. File says " << n << ", expected " << expectedSize << endl;
        return false;
    }

    matrix.resize(n, vector<double>(n));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            file >> matrix[i][j];

    file.close();
    return true;
}

void writeMatrix(const string& filename, const vector<vector<double>>& matrix) {
    ofstream file(filename);
    int n = matrix.size();
    file << n << endl;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            file << matrix[i][j] << " ";
        file << endl;
    }
    file.close();
}

vector<vector<double>> multiplyMatricesParallel(const vector<vector<double>>& A,
    const vector<vector<double>>& B,
    int numThreads) {
    int n = A.size();
    vector<vector<double>> C(n, vector<double>(n, 0.0));

    omp_set_num_threads(numThreads);

#pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }

    return C;
}

vector<vector<double>> multiplyMatricesSequential(const vector<vector<double>>& A,
    const vector<vector<double>>& B) {
    int n = A.size();
    vector<vector<double>> C(n, vector<double>(n, 0.0));

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];

    return C;
}

int main(int argc, char* argv[]) {
    int N = (argc > 1) ? atoi(argv[1]) : 400;
    int numThreads = (argc > 2) ? atoi(argv[2]) : 4;
    int useSequential = (argc > 3) ? atoi(argv[3]) : 0;
#ifdef _OPENMP
    cout << "OpenMP is ENABLED! Version: " << _OPENMP << endl;
#else
    cout << "OpenMP is DISABLED!" << endl;
#endif


    cout << "========================================" << endl;
    cout << "Matrix size: " << N << "x" << N << endl;
    cout << "Threads: " << numThreads << endl;
    cout << "Mode: " << (useSequential ? "Sequential" : "Parallel (OpenMP)") << endl;
    cout << "========================================" << endl;

    // ГЛАВНОЕ: сами создаём имена файлов с нужным размером
    string filename_A = "matrix_A_" + to_string(N) + ".txt";
    string filename_B = "matrix_B_" + to_string(N) + ".txt";

    cout << "Reading A from: " << filename_A << endl;
    cout << "Reading B from: " << filename_B << endl;

    vector<vector<double>> A, B;

    if (!readMatrix(filename_A, A, N)) return -1;
    if (!readMatrix(filename_B, B, N)) return -1;

    cout << "Matrices loaded, starting multiplication..." << endl;

    auto start = high_resolution_clock::now();

    vector<vector<double>> C;
    if (useSequential) {
        C = multiplyMatricesSequential(A, B);
    }
    else {
        C = multiplyMatricesParallel(A, B, numThreads);
    }

    auto end = high_resolution_clock::now();
    duration<double> elapsed = end - start;

    cout << "Calculation time: " << elapsed.count() << " seconds" << endl;

    string filename_result = "matrix_result_" + to_string(N) + "_threads_" + to_string(numThreads) + ".txt";
    writeMatrix(filename_result, C);
    cout << "Result saved to: " << filename_result << endl;
    // Сохраняем время в файл
    ofstream timeFile("times.txt", ios::app);
    timeFile << N << " " << numThreads << " " << elapsed.count() << " " << useSequential << endl;
    timeFile.close();
    return 0;
}