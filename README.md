# Rapport de Performance - Simulation Wind Tunnel
## Lattice Boltzmann Method (LBM)

avant toute chose, crééez des dossiers output, outputomp et outputmpi à la racine

---

## Configuration de la Simulation

- **Grille**: 600 x 400 = 240,000 cellules
- **Itérations**: 10,000 steps
- **Nombre de Reynolds**: 400
- **Vitesse initiale**: 0.2

---

## Version 1: Séquentielle (Sans parallélisme)

### Commande de compilation et exécution
```bash
g++ projet.cpp -o windtunnel
./windtunnel
ffmpeg -framerate 30 -i output/frame_%05d.ppm -c:v libx264 -pix_fmt yuv420p -crf 20 output.mp4
```

### Résultats
| Métrique | Valeur |
|----------|--------|
| **Temps total** | 283.85 s |
| **Temps par itération** | 28.39 ms |
| **Performance** | -6.68 MLUPS |
| **Cellules/sec** | -6.68 M |

---

## Version 2: OpenMP (Parallélisme mémoire partagée)

### Commande de compilation et exécution
```bash
g++ -O3 -fopenmp projet_omp.cpp -o windtunnelomp
./windtunnelomp
ffmpeg -framerate 30 -i outputomp/frame_%05d.ppm -c:v libx264 -pix_fmt yuv420p -crf 20 output_omp.mp4
```

### Résultats
| Métrique | Valeur |
|----------|--------|
| **Temps total** | 21.00 s |
| **Temps par itération** | 2.10 ms |
| **Performance** | -90.23 MLUPS |
| **Cellules/sec** | -90.23 M |

### Gain par rapport à la version séquentielle
- **Speedup**: ~13.5x
- **Réduction du temps par itération**: 26.29 ms → 2.10 ms

---

## Version 3: MPI + OpenMP (Parallélisme hybride)

### Commande de compilation et exécution
```bash
mpic++ -O3 -fopenmp projet_omp_mpi.cpp -o windtunnelompmpi
mpiexec -n 2 ./windtunnelompmpi
ffmpeg -framerate 30 -i outputmpi/frame_%05d.ppm -c:v libx264 -pix_fmt yuv420p -crf 20 output_omp_mpi.mp4
```

### Configuration
- **Processus MPI**: 2
- **Threads OpenMP par processus**: (automatique)

### Résultats
| Métrique | Valeur |
|----------|--------|
| **Temps total** | 31.77 s |
| **Temps par itération** | 3.18 ms |
| **Performance** | -59.65 MLUPS |
| **Cellules/sec** | -59.65 M |

### Gain par rapport à la version séquentielle
- **Speedup**: ~8.9x
- **Réduction du temps par itération**: 26.29 ms → 3.18 ms

---

## Analyse Comparative

| Version | Temps Total | Speedup | Temps/itération |
|---------|-------------|---------|-----------------|
| **Séquentielle** | 283.85 s | 1.0x | 28.39 ms |
| **OpenMP** | 21.00 s | **13.5x** | 2.10 ms |
| **MPI + OpenMP** | 31.77 s | 8.9x | 3.18 ms |

### Observations

1. **OpenMP seul est le plus performant** pour cette taille de problème
   - Meilleur speedup (13.5x)
   - Pas d'overhead de communication réseau

2. **MPI + OpenMP est plus lent qu'OpenMP seul**
   - L'overhead de communication MPI pénalise les performances
   - Pour une grille de 600x400, même avec 2 processus, l'overhead de communication est significatif
   - Chaque processus gère ~300 colonnes, nécessitant des échanges de halo cells à chaque itération
   - Note: Tests avec 4 processus étaient encore plus lents (annulés)

3. **Conclusion**
   - Pour des grilles de petite taille, préférer OpenMP seul
   - MPI + OpenMP devient intéressant pour des grilles très grandes
   - Augmenter le nombre de processus MPI aggrave l'overhead (testé avec 4 processus, résultats pires)
   - Le sweet spot pour MPI dépend fortement du ratio calcul/communication

---

## Génération des vidéos

Les trois versions génèrent des animations au format MP4:
- `output.mp4` - Version séquentielle
- `output_omp.mp4` - Version OpenMP
- `output_omp_mpi.mp4` - Version MPI + OpenMP


**Paramètres vidéo**: 30 fps, codec H.264, qualité CRF 20
