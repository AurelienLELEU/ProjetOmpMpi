#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <sstream>
#include <iomanip>
#include <omp.h>
#include <chrono>

const int NX = 600, NY = 400;                 // taille de la grille
const int NUM_STEPS = 10000, SAVE_EVERY = 10; // nombre d'itérations et nombre d'itérations entre sauvegarde d'image
const double U_MAX = 0.2, REYNOLDS = 400.0;   // vitesse du vent de gauche et nombre de Reynolds (elevé pour turbulence)
const double VISCOSITY = U_MAX * NY / REYNOLDS;
const std::string OUTPUT_DIR = "outputomp";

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
    std::vector<Cell> grid;
    double tau;

    Cell &at(int x, int y) { return grid[x * NY + y]; } // accès à la cellule (x, y)

public:
    WindTunnel() : grid(NX * NY), tau(3.0 * VISCOSITY + 0.5) // initialisation de la grille et du temps de relaxation
    {
        for (int x = 0; x < NX; x++)
            for (int y = 0; y < NY; y++)
            {
                at(x, y).obstacle = false;                // initialement pas d'obstacle
                at(x, y).setEquilibrium(1.0, U_MAX, 0.0); // condition initiale: fluide en mouvement vers la droite
            }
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
        applyVelocityGradient(); // gradient de vitesse près des obstacles, pour que la simul commence avec du flux ralenti devant et derriere les obstacle, comme ça les flux se stabilisent plus vite
    }

    void applyVelocityGradient()
    {
        const int GRADIENT_LENGTH = 50; // nombre de cellules sur lesquelles appliquer le gradient
        for (int x = 0; x < NX; x++)
        {
            for (int y = 0; y < NY; y++)
            {
                if (at(x, y).obstacle)
                    continue;
                int distLeft = GRADIENT_LENGTH + 1, distRight = GRADIENT_LENGTH + 1;
                for (int d = 1; d <= GRADIENT_LENGTH && (distLeft > GRADIENT_LENGTH || distRight > GRADIENT_LENGTH); d++)
                {
                    if (distLeft > GRADIENT_LENGTH && x - d >= 0 && at(x - d, y).obstacle)
                        distLeft = d;
                    if (distRight > GRADIENT_LENGTH && x + d < NX && at(x + d, y).obstacle)
                        distRight = d;
                }

                // Calculer la vitesse selon la distance à l'obstacle
                double velocity = U_MAX;
                if (distLeft <= GRADIENT_LENGTH)
                    velocity = U_MAX * distLeft / GRADIENT_LENGTH; // Décélération avant obstacle
                else if (distRight <= GRADIENT_LENGTH)
                    velocity = U_MAX * (1.0 - distRight / GRADIENT_LENGTH); // Accélération après obstacle

                at(x, y).setEquilibrium(1.0, velocity, 0.0);
            }
        }
    }

    void addRectangle(int x1, int y1, int x2, int y2) // ajouter un obstacle rectangulaire/carré
    {
        for (int x = std::max(0, x1); x <= std::min(NX - 1, x2); x++)
            for (int y = std::max(0, y1); y <= std::min(NY - 1, y2); y++)
            {
                at(x, y).obstacle = true;
                for (int i = 0; i < Q; i++)
                    at(x, y).f[i] = 0.0;
            }
    }

    void addCircle(int centerX, int centerY, int radius) // ajouter un obstacle circulaire
    {
        for (int x = std::max(0, centerX - radius); x <= std::min(NX - 1, centerX + radius); x++)
            for (int y = std::max(0, centerY - radius); y <= std::min(NY - 1, centerY + radius); y++)
                if ((x - centerX) * (x - centerX) + (y - centerY) * (y - centerY) <= radius * radius)
                {
                    at(x, y).obstacle = true;
                    for (int i = 0; i < Q; i++)
                        at(x, y).f[i] = 0.0;
                }
    }

    void collide() // étape de collision
    {
#pragma omp parallel for collapse(2)
        for (int x = 0; x < NX; x++)
        {
            for (int y = 0; y < NY; y++)
            {
                Cell &cell = at(x, y);
                if (cell.obstacle)
                    continue;

                cell.rho = cell.ux = cell.uy = 0.0; // calculer densité et vitesse
                for (int i = 0; i < Q; i++)         // somme des fonctions de distribution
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

    void stream() // étape de propagation
    {
        std::vector<Cell> nextGrid = grid; // grille temporaire pour la prochaine étape

#pragma omp parallel for collapse(2)
        for (int x = 0; x < NX; x++)
        {
            for (int y = 0; y < NY; y++)
            {
                if (at(x, y).obstacle)
                    continue;
                for (int i = 0; i < Q; i++)
                {
                    int xPrev = x - EX[i], yPrev = y - EY[i]; // position précédente selon la direction i
                    bool wall = (yPrev < 0 || yPrev >= NY);   // vérifier si on touche un mur haut/bas
                    if (wall)
                    {
                        yPrev = y; // Mur haut/bas
                    }

                    if (xPrev < 0)
                        nextGrid[x * NY + y].f[i] = at(x, y).f[i]; // Entrée
                    else if (xPrev >= NX)
                        nextGrid[x * NY + y].f[i] = at(NX - 1, yPrev).f[i]; // Sortie
                    else if (at(xPrev, yPrev).obstacle || (wall && EY[i] != 0))
                        nextGrid[x * NY + y].f[i] = at(x, y).f[OPP[i]]; // Bounce-back sur obstacle ou mur
                    else
                        nextGrid[x * NY + y].f[i] = at(xPrev, yPrev).f[i]; // Propagation normale
                }
            }
        }
        grid = nextGrid; // mettre à jour la grille

        for (int y = 0; y < NY; y++)
        {
            if (!at(0, y).obstacle)
                at(0, y).setEquilibrium(1.0, U_MAX, 0.0);
            if (!at(NX - 1, y).obstacle)
            {
                at(NX - 1, y).rho = at(NX - 2, y).rho;
                at(NX - 1, y).ux = at(NX - 2, y).ux;
                at(NX - 1, y).uy = at(NX - 2, y).uy;
            }
        }
    }

    void saveImage(int step) // sauvegarde l'état actuel de la simulation en image PPM
    {
        std::ostringstream filename;
        filename << OUTPUT_DIR << "/frame_" << std::setfill('0') << std::setw(5) << step << ".ppm";

        std::ofstream file(filename.str(), std::ios::binary);

        file << "P6\n"
             << NX << " " << NY << "\n255\n";

        std::vector<unsigned char> image(NX * NY * 3);

        // dessiner la pression avec un gradient bleu (pression faible), noir (neutre), rouge (pression élevée)
        for (int y = 0; y < NY; y++)
        {
            for (int x = 0; x < NX; x++)
            {
                int idx = ((NY - 1 - y) * NX + x) * 3;

                if (at(x, y).obstacle)
                {
                    // les obstacles sont affichés en gris
                    image[idx] = image[idx + 1] = image[idx + 2] = 50;
                }
                else
                {
                    // normaliser la densité (pression) entre 0 et 1
                    double value = std::max(0.0, std::min(1.0, (at(x, y).rho - PRESSURE_MIN) / PRESSURE_RANGE));

                    // gradient bleu noir rouge
                    image[idx] = (value >= 0.51) ? (unsigned char)(255 * (2.0 * value - 1.0)) : 0;    // R: actif si pression > 0.51
                    image[idx + 1] = 0;                                                               // G: toujours 0 (pas de vert)
                    image[idx + 2] = (value < 0.49) ? (unsigned char)(255 * (1.0 - 2.0 * value)) : 0; // B: actif si pression < 0.49
                }
            }
        }

        // afficher la vitesse sous forme de flèches blanches (j'ai triché un peu en utilisant une IA pour générer cette partie)
        const int ARROW_SPACING = 20;    // distance entre deuxe flèches (en pixels)
        const double ARROW_SCALE = 50.0; // Multiplicateur pour rendre les flèches visibles

        for (int y = ARROW_SPACING / 2; y < NY; y += ARROW_SPACING)
        {
            for (int x = ARROW_SPACING / 2; x < NX; x += ARROW_SPACING)
            {
                if (at(x, y).obstacle)
                    continue; // pas de flèche sur les obstacles

                // calculer la norme de la vitesse pour filtrer les zones statiques
                double velNorm = std::sqrt(at(x, y).ux * at(x, y).ux + at(x, y).uy * at(x, y).uy);
                if (velNorm < 0.05)
                    continue; // ignorer les vitesses négligeables

                // calculer la direction et longueur de la flèche
                int dx = (int)(at(x, y).ux * ARROW_SCALE);
                int dy = (int)(at(x, y).uy * ARROW_SCALE);

                // dessiner la ligne principale de la flèche (blanc)
                drawLine(image, x, y, x + dx, y + dy, 255, 255, 255);

                // dessiner la pointe de la flèche (deux segments formant un "V")
                if (velNorm > 0.02)
                {
                    double angle = std::atan2(dy, dx); // angle de la flèche
                    // calculer les deux extrémités de la pointe (angle ±0.5 radians ≈ ±30°)
                    int tipX1 = x + dx - (int)(5 * std::cos(angle + 0.5));
                    int tipY1 = y + dy - (int)(5 * std::sin(angle + 0.5));
                    int tipX2 = x + dx - (int)(5 * std::cos(angle - 0.5));
                    int tipY2 = y + dy - (int)(5 * std::sin(angle - 0.5));
                    // dessiner les deux branches de la pointe
                    drawLine(image, x + dx, y + dy, tipX1, tipY1, 255, 255, 255);
                    drawLine(image, x + dx, y + dy, tipX2, tipY2, 255, 255, 255);
                }
            }
        }

        // écrire le buffer complet dans le fichier
        file.write((char *)image.data(), image.size());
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

        std::cout << "Grille: " << NX << "x" << NY << " = " << (NX * NY) << " cellules\n";
        std::cout << "Iterations: " << NUM_STEPS << "\n";
        std::cout << "Reynolds: " << REYNOLDS << " | Vitesse: " << U_MAX << "\n";
        std::cout << "OpenMP threads: " << numThreads << "\n\n";

        auto startTotal = high_resolution_clock::now();

        for (int step = 0; step < NUM_STEPS; step++)
        {
            collide();
            stream();

            if (step % SAVE_EVERY == 0)
            {
                saveImage(step / SAVE_EVERY);
                std::cout << "Step " << step << "/" << NUM_STEPS << "\n";
            }
        }

        auto endTotal = high_resolution_clock::now();
        double totalTime = duration<double>(endTotal - startTotal).count();

        // Affichage des métriques
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Temps total:           " << totalTime << " s\n";
        std::cout << "Temps par iteration:   " << (totalTime / NUM_STEPS * 1000) << " ms\n";

        double mlups = (NX * NY * NUM_STEPS) / (totalTime * 1e6);
        std::cout << "\nPerformance:           " << mlups << " MLUPS\n";
        std::cout << "Cellules/sec:          " << (NX * NY * NUM_STEPS / totalTime / 1e6) << " M\n";
    }
};

int main()
{
    WindTunnel simulation;
    simulation.loadObstacle("obstacle.txt");
    simulation.run();

    return 0;
}
