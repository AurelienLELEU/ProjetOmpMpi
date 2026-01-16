#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <sstream>
#include <iomanip>
#include <omp.h>
#include <mpi.h>
#include <chrono>

const int NX = 600, NY = 400;                 // taille de la grille
const int NUM_STEPS = 10000, SAVE_EVERY = 10; // nombre d'itérations et nombre d'itérations entre sauvegarde d'image
const double U_MAX = 0.2, REYNOLDS = 400.0;   // vitesse du vent de gauche et nombre de Reynolds (elevé pour turbulence)
const double VISCOSITY = U_MAX * NY / REYNOLDS;
const std::string OUTPUT_DIR = "outputmpi";

const double PRESSURE_MIN = 0.85, PRESSURE_RANGE = 0.3;

// modèle utilisé Lattice Boltzmann

const int Q = 9;                                                                                           // nombre de directions (centre + 8 voisins)
const int EX[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};                                                          // directions x
const int EY[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};                                                          // directions y
const double W[Q] = {4.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36}; // poids associés à chaque direction
const int OPP[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};                                                            // directions opposées 0 (immobile n'a pas de contraire, donc 0), 1<->3, 2<->4, 5<->7, 6<->8

struct Cell
{
    double f[Q], rho, ux, uy; // fonction de distribution, densité, vitesse x et y
    bool obstacle;            // true si la cellule est un obstacle

    void setEquilibrium(double density, double velX, double velY)
    {
        rho = density;
        ux = velX;
        uy = velY;
        double velocitySquared = 1.5 * (ux * ux + uy * uy);
        for (int i = 0; i < Q; i++)
        {
            double dotProduct = 3.0 * (EX[i] * ux + EY[i] * uy);
            f[i] = W[i] * rho * (1.0 + dotProduct + 0.5 * dotProduct * dotProduct - velocitySquared); // fonction de distribution à l'équilibre
        }
    }
};

class WindTunnel
{
    std::vector<Cell> grid; // grille locale de ce processus (avec cellules fantômes)
    double tau;
    int rank, numProcs; // rang et nombre total de processus MPI
    int xStart, xEnd;   // indices globaux du domaine local (sans cellules fantômes)
    int localNX;        // largeur du domaine local (avec cellules fantômes: +2 pour gauche/droite)

    Cell &at(int x, int y) { return grid[x * NY + y]; } // accès à la cellule locale (x, y)

public:
    // constructeur avec décomposition pour MPI
    WindTunnel(int mpiRank, int mpiNumProcs) : rank(mpiRank), numProcs(mpiNumProcs), tau(3.0 * VISCOSITY + 0.5)
    {
        // décomposer la grille en X (chaque processus gère une bande verticale)
        int baseWidth = NX / numProcs;
        int remainder = NX % numProcs;

        // calculer les bornes du domaine local (indices globaux)
        xStart = rank * baseWidth + std::min(rank, remainder);
        int width = baseWidth + (rank < remainder ? 1 : 0);
        xEnd = xStart + width;

        // allouer la grille locale avec cellules fantômes (halo cells)
        // +2 en X : 1 cellule fantôme à gauche, 1 à droite
        localNX = width + 2;
        grid.resize(localNX * NY);

        // initialiser la grille locale
        for (int x = 0; x < localNX; x++)
            for (int y = 0; y < NY; y++)
            {
                at(x, y).obstacle = false;
                at(x, y).setEquilibrium(1.0, U_MAX, 0.0);
            }

        std::cout << "[Rank " << rank << "] Domaine: x=" << xStart << "-" << xEnd
                  << " (largeur locale=" << width << ", avec fantômes=" << localNX << ")\n";
    }

    void loadObstacle(const std::string &filename) // chargement des obstacles depuis le fichier txt
    {
        std::ifstream file(filename);
        std::string line, shape;
        while (std::getline(file, line))
        {
            if (line.empty() || line[0] == '#')
                continue;
            std::istringstream iss(line);
            iss >> shape;
            if (shape == "rectangle")
            {
                int x1, y1, x2, y2;
                iss >> x1 >> y1 >> x2 >> y2;
                addRectangle(x1, y1, x2, y2);
            }
            else if (shape == "circle")
            {
                int cx, cy, r;
                iss >> cx >> cy >> r;
                addCircle(cx, cy, r);
            }
        }
        applyVelocityGradient();
    }

    void applyVelocityGradient()
    {
        const int GRADIENT_LENGTH = 50;
        // boucler sur les cellules réelles (pas les fantômes)
        for (int localX = 1; localX < localNX - 1; localX++)
        {
            int globalX = xStart + localX - 1; // convertir en coordonnée globale
            for (int y = 0; y < NY; y++)
            {
                if (at(localX, y).obstacle)
                    continue;
                int distLeft = GRADIENT_LENGTH + 1, distRight = GRADIENT_LENGTH + 1;

                // chercher obstacle à gauche/droite dans la grille GLOBALE
                for (int d = 1; d <= GRADIENT_LENGTH && (distLeft > GRADIENT_LENGTH || distRight > GRADIENT_LENGTH); d++)
                {
                    int leftGlobalX = globalX - d;
                    int rightGlobalX = globalX + d;

                    // convertir en coordonnées locales si dans notre domaine
                    if (distLeft > GRADIENT_LENGTH && leftGlobalX >= xStart && leftGlobalX < xEnd)
                    {
                        int leftLocalX = leftGlobalX - xStart + 1;
                        if (at(leftLocalX, y).obstacle)
                            distLeft = d;
                    }
                    if (distRight > GRADIENT_LENGTH && rightGlobalX >= xStart && rightGlobalX < xEnd)
                    {
                        int rightLocalX = rightGlobalX - xStart + 1;
                        if (at(rightLocalX, y).obstacle)
                            distRight = d;
                    }
                }

                double velocity = U_MAX;
                if (distLeft <= GRADIENT_LENGTH)
                    velocity = U_MAX * distLeft / GRADIENT_LENGTH;
                else if (distRight <= GRADIENT_LENGTH)
                    velocity = U_MAX * (1.0 - distRight / GRADIENT_LENGTH);

                at(localX, y).setEquilibrium(1.0, velocity, 0.0);
            }
        }
    }

    void addRectangle(int x1, int y1, int x2, int y2)
    {
        // ajouter obstacle seulement si dans notre domaine local
        for (int globalX = std::max(xStart, x1); globalX <= std::min(xEnd - 1, x2); globalX++)
        {
            int localX = globalX - xStart + 1; // +1 pour cellule fantôme gauche
            for (int y = std::max(0, y1); y <= std::min(NY - 1, y2); y++)
            {
                at(localX, y).obstacle = true;
                for (int i = 0; i < Q; i++)
                    at(localX, y).f[i] = 0.0;
            }
        }
    }

    void addCircle(int centerX, int centerY, int radius)
    {
        for (int globalX = std::max(xStart, centerX - radius); globalX <= std::min(xEnd - 1, centerX + radius); globalX++)
        {
            int localX = globalX - xStart + 1;
            for (int y = std::max(0, centerY - radius); y <= std::min(NY - 1, centerY + radius); y++)
            {
                if ((globalX - centerX) * (globalX - centerX) + (y - centerY) * (y - centerY) <= radius * radius)
                {
                    at(localX, y).obstacle = true;
                    for (int i = 0; i < Q; i++)
                        at(localX, y).f[i] = 0.0;
                }
            }
        }
    }

    // Envoyer/recevoir les cellules fantômes avec les processus voisins
    void exchangeHaloCells()
    {
        // buffers pour l'échange MPI (toute une colonne de cellules)
        std::vector<Cell> sendLeft(NY), recvLeft(NY);
        std::vector<Cell> sendRight(NY), recvRight(NY);

        // envoyer à gauche: colonne localX=1 (première cellule réelle)
        // envoyer à droite: colonne localX=localNX-2 (dernière cellule réelle)
        for (int y = 0; y < NY; y++)
        {
            sendLeft[y] = at(1, y);
            sendRight[y] = at(localNX - 2, y);
        }

        // échanger avec le voisin de gauche
        if (rank > 0)
        {
            MPI_Sendrecv(sendLeft.data(), NY * sizeof(Cell), MPI_BYTE, rank - 1, 0,
                         recvLeft.data(), NY * sizeof(Cell), MPI_BYTE, rank - 1, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // copier dans la cellule fantôme gauche (localX=0)
            for (int y = 0; y < NY; y++)
                at(0, y) = recvLeft[y];
        }

        // échanger avec le voisin de droite
        if (rank < numProcs - 1)
        {
            MPI_Sendrecv(sendRight.data(), NY * sizeof(Cell), MPI_BYTE, rank + 1, 1,
                         recvRight.data(), NY * sizeof(Cell), MPI_BYTE, rank + 1, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // copier dans la cellule fantôme droite (localX=localNX-1)
            for (int y = 0; y < NY; y++)
                at(localNX - 1, y) = recvRight[y];
        }
    }

    void collide() // étape de collision (sur le domaine local uniquement)
    {
#pragma omp parallel for collapse(2)
        // boucler sur les cellules réelles (pas les fantômes)
        for (int localX = 1; localX < localNX - 1; localX++)
        {
            for (int y = 0; y < NY; y++)
            {
                Cell &cell = at(localX, y);
                if (cell.obstacle)
                    continue;

                cell.rho = cell.ux = cell.uy = 0.0;
                for (int i = 0; i < Q; i++)
                {
                    cell.rho += cell.f[i];
                    cell.ux += cell.f[i] * EX[i];
                    cell.uy += cell.f[i] * EY[i];
                }
                cell.ux /= cell.rho;
                cell.uy /= cell.rho;

                // BGK (Bhatnagar-Gross-Krook) vers l'équilibre

                double velocitySquared = 1.5 * (cell.ux * cell.ux + cell.uy * cell.uy);
                // Terme quadratique : -1.5 * norme de u carrée (dans la formule de l'équilibre de Maxwell-Boltzmann)

                for (int i = 0; i < Q; i++)
                {
                    // Produit scalaire : e_i · u (vitesse sur la direction i)
                    double dotProduct = 3.0 * (EX[i] * cell.ux + EY[i] * cell.uy);

                    // Fonction d'équilibre de Maxwell-Boltzmann discrétisée (approximation à l'ordre 2)
                    double fEquilibrium = W[i] * cell.rho * (1.0 + dotProduct + 0.5 * dotProduct * dotProduct - velocitySquared);

                    // Relaxation BGK : f_i^nouveau = f_i^ancien - (f_i - f_i^eq) / τ
                    // Plus tau est grand, plus la relaxation est lente (fluide moins visqueux)
                    cell.f[i] += -(cell.f[i] - fEquilibrium) / tau;
                }
            }
        }
    }

    void stream() // étape de propagation (sur le domaine local)
    {
        std::vector<Cell> nextGrid = grid; // grille temporaire pour la prochaine étape

#pragma omp parallel for collapse(2)
        // boucler sur les cellules réelles (pas les fantômes)
        for (int localX = 1; localX < localNX - 1; localX++)
        {
            for (int y = 0; y < NY; y++)
            {
                if (at(localX, y).obstacle)
                    continue;

                for (int i = 0; i < Q; i++)
                {
                    int localXPrev = localX - EX[i], yPrev = y - EY[i];
                    bool wall = (yPrev < 0 || yPrev >= NY);

                    if (wall)
                        yPrev = y;

                    // vérifier si on doit chercher dans les cellules fantômes
                    if (localXPrev < 0 || localXPrev >= localNX)
                    {
                        int globalX = xStart + localX - 1;
                        if (globalX == 0)
                            nextGrid[localX * NY + y].f[i] = at(localX, y).f[i]; // entrée (bord gauche global)
                        else if (globalX == NX - 1)
                            nextGrid[localX * NY + y].f[i] = at(localX - 1, yPrev).f[i]; // sortie (bord droit global)
                    }
                    else if (at(localXPrev, yPrev).obstacle || (wall && EY[i] != 0))
                        nextGrid[localX * NY + y].f[i] = at(localX, y).f[OPP[i]]; // bounce-back
                    else
                        nextGrid[localX * NY + y].f[i] = at(localXPrev, yPrev).f[i]; // propagation normale
                }
            }
        }
        grid = nextGrid;

        // conditions aux limites (seulement pour les processus aux bords globaux)
        if (rank == 0) // bord gauche global : entrée du vent
        {
            for (int y = 0; y < NY; y++)
            {
                if (!at(1, y).obstacle) // localX=1 est la première cellule réelle
                    at(1, y).setEquilibrium(1.0, U_MAX, 0.0);
            }
        }

        if (rank == numProcs - 1) // bord droit global : sortie
        {
            for (int y = 0; y < NY; y++)
            {
                if (!at(localNX - 2, y).obstacle) // localX=localNX-2 est la dernière cellule réelle
                {
                    at(localNX - 2, y).rho = at(localNX - 3, y).rho;
                    at(localNX - 2, y).ux = at(localNX - 3, y).ux;
                    at(localNX - 2, y).uy = at(localNX - 3, y).uy;
                }
            }
        }
    }

    void saveImage(int step) // sauvegarder image (collecte MPI des données de tous les processus)
    {
        // on collecte les grilles locales avec MPI_Gatherv (seulement cellules réelles, pas fantômes)
        int localWidth = localNX - 2; // nombre de cellules réelles
        std::vector<Cell> localData(localWidth * NY);
        for (int localX = 1; localX < localNX - 1; localX++)
        {
            for (int y = 0; y < NY; y++)
            {
                localData[(localX - 1) * NY + y] = at(localX, y);
            }
        }

        // calculer les tailles et déplacements pour MPI_Gatherv
        std::vector<int> recvCounts(numProcs);
        std::vector<int> displs(numProcs);

        int sendCount = localWidth * NY * sizeof(Cell);
        MPI_Gather(&sendCount, 1, MPI_INT, recvCounts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank == 0)
        {
            displs[0] = 0;
            for (int i = 1; i < numProcs; i++)
                displs[i] = displs[i - 1] + recvCounts[i - 1];
        }

        // collecter toutes les données sur le processus 0
        std::vector<Cell> globalGrid;
        if (rank == 0)
            globalGrid.resize(NX * NY);

        MPI_Gatherv(localData.data(), sendCount, MPI_BYTE,
                    globalGrid.data(), recvCounts.data(), displs.data(), MPI_BYTE,
                    0, MPI_COMM_WORLD);

        // generation de l'image comme dans les autres algos
        if (rank == 0)
        {
            std::ostringstream filename;
            filename << OUTPUT_DIR << "/frame_" << std::setfill('0') << std::setw(5) << step << ".ppm";

            std::ofstream file(filename.str(), std::ios::binary);
            file << "P6\n"
                 << NX << " " << NY << "\n255\n";

            std::vector<unsigned char> image(NX * NY * 3);

            // dessiner la pression
            for (int y = 0; y < NY; y++)
            {
                for (int x = 0; x < NX; x++)
                {
                    int idx = ((NY - 1 - y) * NX + x) * 3;
                    Cell &cell = globalGrid[x * NY + y];

                    if (cell.obstacle)
                    {
                        image[idx] = image[idx + 1] = image[idx + 2] = 50;
                    }
                    else
                    {
                        double value = std::max(0.0, std::min(1.0, (cell.rho - PRESSURE_MIN) / PRESSURE_RANGE));
                        image[idx] = (value >= 0.51) ? (unsigned char)(255 * (2.0 * value - 1.0)) : 0;
                        image[idx + 1] = 0;
                        image[idx + 2] = (value < 0.49) ? (unsigned char)(255 * (1.0 - 2.0 * value)) : 0;
                    }
                }
            }

            // dessiner les flèches de vitesse
            const int ARROW_SPACING = 20;
            const double ARROW_SCALE = 50.0;

            for (int y = ARROW_SPACING / 2; y < NY; y += ARROW_SPACING)
            {
                for (int x = ARROW_SPACING / 2; x < NX; x += ARROW_SPACING)
                {
                    Cell &cell = globalGrid[x * NY + y];
                    if (cell.obstacle)
                        continue;

                    double velNorm = std::sqrt(cell.ux * cell.ux + cell.uy * cell.uy);
                    if (velNorm < 0.05)
                        continue;

                    int dx = (int)(cell.ux * ARROW_SCALE);
                    int dy = (int)(cell.uy * ARROW_SCALE);

                    drawLine(image, x, y, x + dx, y + dy, 255, 255, 255);

                    if (velNorm > 0.02)
                    {
                        double angle = std::atan2(dy, dx);
                        int tipX1 = x + dx - (int)(5 * std::cos(angle + 0.5));
                        int tipY1 = y + dy - (int)(5 * std::sin(angle + 0.5));
                        int tipX2 = x + dx - (int)(5 * std::cos(angle - 0.5));
                        int tipY2 = y + dy - (int)(5 * std::sin(angle - 0.5));
                        drawLine(image, x + dx, y + dy, tipX1, tipY1, 255, 255, 255);
                        drawLine(image, x + dx, y + dy, tipX2, tipY2, 255, 255, 255);
                    }
                }
            }

            file.write((char *)image.data(), image.size());
        }
    }

    void drawLine(std::vector<unsigned char> &img, int x0, int y0, int x1, int y1,
                  unsigned char r, unsigned char g, unsigned char b)
    {
        // algorithme de Bresenham
        int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
        int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
        int err = dx + dy, e2;

        while (true)
        {
            if (x0 >= 0 && x0 < NX && y0 >= 0 && y0 < NY)
            {
                int idx = ((NY - 1 - y0) * NX + x0) * 3;
                img[idx] = r;
                img[idx + 1] = g;
                img[idx + 2] = b;
            }
            if (x0 == x1 && y0 == y1)
                break;
            e2 = 2 * err;
            if (e2 >= dy)
            {
                err += dy;
                x0 += sx;
            }
            if (e2 <= dx)
            {
                err += dx;
                y0 += sy;
            }
        }
    }

    void run()
    {
        using namespace std::chrono;
        int numThreads = 1;
#pragma omp parallel
        {
#pragma omp single
            numThreads = omp_get_num_threads();
        }

        if (rank == 0)
        {
            std::cout << "Grille: " << NX << "x" << NY << " = " << (NX * NY) << " cellules\n";
            std::cout << "Iterations: " << NUM_STEPS << "\n";
            std::cout << "Reynolds: " << REYNOLDS << " | Vitesse: " << U_MAX << "\n";
            std::cout << "MPI processus: " << numProcs << " | OpenMP threads: " << numThreads << " par processus\n";
            std::cout << "Total threads: " << (numProcs * numThreads) << "\n\n";
        }

        auto startTotal = high_resolution_clock::now();

        for (int step = 0; step < NUM_STEPS; step++)
        {
            collide();

            // synchronisation MPI: échanger les cellules frontières
            exchangeHaloCells();
            MPI_Barrier(MPI_COMM_WORLD); // synchroniser tous les processus

            // propagation (utilise les cellules fantômes mises à jour)
            stream();

            // sauvegarde de l'image (collecte MPI sur processus 0)
            if (step % SAVE_EVERY == 0)
            {
                saveImage(step / SAVE_EVERY);
                if (rank == 0)
                    std::cout << "Step " << step << "/" << NUM_STEPS << "\n";
            }
        }

        auto endTotal = high_resolution_clock::now();
        double totalTime = duration<double>(endTotal - startTotal).count();

        // Affichage des métriques sur processus 0
        if (rank == 0)
        {
            // Affichage des métriques
            std::cout << std::fixed << std::setprecision(4);
            std::cout << "Temps total:           " << totalTime << " s\n";
            std::cout << "Temps par iteration:   " << (totalTime / NUM_STEPS * 1000) << " ms\n";

            double mlups = (NX * NY * NUM_STEPS) / (totalTime * 1e6);
            std::cout << "\nPerformance:           " << mlups << " MLUPS\n";
            std::cout << "Cellules/sec:          " << (NX * NY * NUM_STEPS / totalTime / 1e6) << " M\n";
        }
    }
};

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, numProcs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    if (rank == 0)
    {
        std::cout << "MPI processus: " << numProcs << "\n";
    }

    WindTunnel simulation(rank, numProcs);
    simulation.loadObstacle("obstacle.txt");
    simulation.run();

    MPI_Finalize();
    return 0;
}
