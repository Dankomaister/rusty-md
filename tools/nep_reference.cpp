// Standalone fixture writer for the double precision NEP_CPU code.
// Deliberately separate from Cargo. Input XYZ must start with species and xyz.
#include "nep.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include "nep_utilities.h"

// The reader fills q_scaler before returning from init_from_file.
// Check NEP4 dimensions against its actual capacity before that call.
// The synthetic layer suite reaches 480 descriptors.
bool fits_scalers(const char *file, int capacity) {
    std::ifstream input(file);
    int nr = -1, na = -1;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string key;
        row >> key;
        if (key == "n_max") {
            if (!(row >> nr >> na) || nr < 0 || na < 0 || nr >= capacity || na >= capacity)
                return false;
        }
        if (key == "l_max") {
            int bands, flag;
            if (nr < 0 || na < 0 || !(row >> bands) || bands < 0 || bands > 8)
                return false;
            while (row >> flag) {
                if (flag && ++bands > 14) return false;
            }
            return row.eof() && nr + 1 + (na + 1) * bands <= capacity;
        }
    }
    return false;
}


int main(int argc, char **argv) {
    const bool timing = argc == 5 && std::string(argv[3]) == "--time";
    if (argc != 4 && !timing) {
        std::cerr << "usage: nep_reference nep.txt model.xyz (output.ref | --time steps)\n";
        return 2;
    }
    NEP model;
    if (!fits_scalers(argv[1], std::size(model.paramb.q_scaler))) {
        std::cerr << "Invalid or oversized NEP4 descriptors for this NEP_CPU build\n";
        return 2;
    }
    model.init_from_file(argv[1], false);
    // The wider synthetic dimension probes require the enlarged work
    // arrays built by shape_cases.py. Avoid calling the stock evaluator
    // on those probes, even if its model reader accepts the parameters.
    const auto& p = model.paramb;
    if (model.annmb.dim > MAX_DIM || p.dim_angular > MAX_DIM_ANGULAR ||
        model.annmb.num_neurons1 > MAX_NEURON || p.n_max_angular >= MAX_NUM_N ||
        p.basis_size_radial >= MAX_NUM_N || p.basis_size_angular >= MAX_NUM_N) {
        std::cerr << "Model exceeds the work arrays in this NEP_CPU build\n";
        return 2;
    }
    std::ifstream xyz(argv[2]);
    int n = 0;
    xyz >> n;
    std::string line;
    std::getline(xyz, line);
    std::getline(xyz, line);
    const auto index = line.find("Lattice=\"");
    if (index == std::string::npos || n < 1)
        throw std::runtime_error("invalid XYZ header");
    std::istringstream lattice(line.substr(index + 9));
    std::vector<double> box(9), x(3*n), u(n), f(3*n), w(9*n);
    std::vector<int> types(n);
    std::vector<double> velocity, mass;
    if (timing) {
        velocity.resize(3*n);
        mass.resize(n);
    }
    for (int i = 0; i < 9; ++i)
        if (!(lattice >> box[i/3 + 3*(i%3)])) throw std::runtime_error("invalid cell");
    for (int i = 0; i < n; ++i) {
        std::string name;
        if (!(xyz >> name >> x[i] >> x[n+i] >> x[2*n+i])) throw std::runtime_error("invalid row");
        if (timing && !(xyz >> velocity[i] >> velocity[n+i] >> velocity[2*n+i] >> mass[i]))
            throw std::runtime_error("expected a rusty-md initial snapshot with velocities and masses");
        std::getline(xyz, line);
        const auto &names = model.element_list;
        auto found = std::find(names.begin(), names.end(), name);
        if (found == names.end()) throw std::runtime_error("unknown element");
        types[i] = found - names.begin();
    }
    model.compute(types, box, x, u, f, w);
    if (timing) {
        // Independent, serial, dt = 1 fs Verlet loop for matched full
        // samples and a rebuild at every step. Never used by Cargo.
        const int steps = std::stoi(argv[4]);
        if (steps < 50 || steps > 10000000) throw std::runtime_error("invalid step count");
        const double conversion = 1.66053906892e-27 * 1.0e10 / 1.602176634e-19;
        std::vector<double> half_kick(n);
        for (int i = 0; i < n; ++i) half_kick[i] = 0.5 / (conversion * mass[i]);
        using clock = std::chrono::steady_clock;
        clock::time_point start;
        double checksum = 0, k100 = 0;
        for (int step = 1; step <= steps + 50; ++step) {
            if (step == 51) start = clock::now();
            for (int d = 0; d < 3; ++d)
                for (int i = 0; i < n; ++i) {
                    const int j = d*n + i;
                    velocity[j] += half_kick[i] * f[j];
                    x[j] += velocity[j];
                }
            model.compute(types, box, x, u, f, w);
            double kinetic = 0;
            for (int d = 0; d < 3; ++d)
                for (int i = 0; i < n; ++i) {
                    const int j = d*n + i;
                    velocity[j] += half_kick[i] * f[j];
                    kinetic += mass[i] * velocity[j] * velocity[j];
                }
            kinetic *= 0.5 * conversion;
            if (step == 100) k100 = kinetic;
            checksum += kinetic + std::accumulate(u.begin(), u.end(), 0.0);
            for (int k = 0; k < 9; ++k)
                checksum += std::accumulate(w.begin()+k*n, w.begin()+(k+1)*n, 0.0);
        }
        const std::chrono::duration<double> elapsed = clock::now() - start;
        if (!std::isfinite(checksum)) throw std::runtime_error("nonfinite reference trajectory");
        std::cout << std::setprecision(17) << elapsed.count()*1e6/steps << ' '
                  << k100 << ' ' << checksum << '\n';
        return 0;
    }
    std::ofstream out(argv[3]);
    out << std::setprecision(17) << std::accumulate(u.begin(), u.end(), 0.0) << '\n';
    for (int k = 0; k < 9; ++k)
        out << std::accumulate(w.begin()+k*n, w.begin()+(k+1)*n, 0.0) << (k%3 == 2 ? '\n' : ' ');
    for (int i = 0; i < n; ++i)
        out << f[i] << ' ' << f[n+i] << ' ' << f[2*n+i] << '\n';
    return out.good() ? 0 : 1;
}
