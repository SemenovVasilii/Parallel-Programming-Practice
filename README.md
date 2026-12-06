# Parallel Programming Practice

Лабораторная работа по параллельному программированию. **Вариант 15 — решение задачи Дирихле для уравнения Пуассона.**

Четыре решателя используют пятиузловую разностную схему и метод Якоби на квадрате. Для MPI сетка распределяется по полосам строк. Весь интерфейс запуска одинаковый, включая проверку результата и сохранение полной сетки.

| Реализация | Исходник | Аргумент запуска |
|---|---|---|
| C и Linux pthreads | [src/pthreads.c](src/pthreads.c) | `c-pthreads` |
| C и MPI | [src/mpi.c](src/mpi.c) | `c-mpi` |
| Python и MPI | [src/poisson_mpi.py](src/poisson_mpi.py) | `python-mpi` |
| C и OpenMP | [src/openmp.c](src/openmp.c) | `c-openmp` |

- **[Отчёт](REPORT.md)** — постановка задачи, алгоритмы, распараллеливание, тесты, методика и локальные измерения.
- **[Гайд по СКЦ и скринкасту](GUIDE.md)** — SSH, загрузка исходников, выделение узлов Slurm, четыре демонстрационных запуска, полные серии до 48 потоков и 112 рангов, сбор данных и запись на Mac.
- **[Локальные результаты](results/local/summary.md)** — 16 конфигураций в Debian/Docker, с тремя измерениями на каждую. [График](results/local/scaling.png)

## Быстрый запуск в Linux

Нужны GCC с OpenMP, GNU Make, MPI с `mpicc` и `mpiexec`, Python 3.8+ с NumPy и mpi4py. Для Slurm используйте окружение из [гайда](GUIDE.md).

```bash
make -j4
bash scripts/launch.sh c-pthreads 4 --n 15 --case quadratic --iters 5000 --tol 1e-10
bash scripts/launch.sh c-mpi      4 --n 15 --case quadratic --iters 5000 --tol 1e-10
bash scripts/launch.sh python-mpi 4 --n 15 --case quadratic --iters 5000 --tol 1e-10
bash scripts/launch.sh c-openmp   4 --n 15 --case quadratic --iters 5000 --tol 1e-10
make test
```

**Docker на Mac или Linux.** Выполните из каталога проекта.

```bash
docker build -t parallel-programming-practice:test .
docker run --rm -v "$PWD:/lab" parallel-programming-practice:test bash -c 'make -j4 && make test'
```

## Параметры

| Параметр | Смысл |
|---|---|
| `--n N` | Число внутренних точек вдоль каждой оси. С границами полный массив имеет размер `(N+2) × (N+2)`. По умолчанию 64. |
| `--iters K` | Число итераций или верхний предел при заданном `--tol`. По умолчанию 1000. |
| `--tol EPS` | Остановка, когда максимальное изменение по сетке не превосходит EPS. |
| `--case NAME` | `sine` (по умолчанию), `quadratic` или `zero`. |
| `--output FILE` | Сохранить полную сетку, включая границу, в текстовый файл с разделителем-пробелом. |

Каждый запуск выдаёт одну строку JSON. `update_inf` — максимум изменения на последней итерации, `residual_inf` — максимум дискретной невязки, `error_inf` — максимальная ошибка относительно аналитического решения внутри области, `seconds` — время вычислительной части. `state` принимает значения `fixed`, `converged` или `iteration_limit`. Число исполнителей должно быть от 1 до `N`.
