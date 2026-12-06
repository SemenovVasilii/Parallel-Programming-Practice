# Запуск на СКЦ «Политехнический» и запись скринкаста

Команды разделены по месту запуска. **Mac** означает ваш локальный Терминал. **СКЦ** означает терминал после подключения по SSH. **Slurm** выдаёт вычислительные ресурсы через `salloc` или `sbatch`. Узел `login1` подходит для подготовки файлов, просмотра очереди и отправки заданий. Все запуски решателей на СКЦ идут через `srun` внутри выделения Slurm.

Начните с окружения и демонстрационного задания. После первого успешного теста поставьте в очередь длинную серию. Скринкаст удобно записать в два фрагмента. Снимите демонстрацию всех четырёх команд в интерактивном выделении, затем после завершения серии снимите таблицу и выводы.

## 1. Подключитесь по SSH

**Mac.** Введите логин из письма СКЦ и путь к своему приватному ключу. Если вы работаете из Windows, те же команды можно выполнять в WSL, а ключ хранить в его домашнем каталоге.

```bash
read "HPC_LOGIN?Логин СКЦ: "
read "HPC_KEY?Абсолютный путь к приватному ключу: "
HPC_HOST=login1.hpc.spbstu.ru
chmod 600 "$HPC_KEY"
ssh -o IdentitiesOnly=yes -i "$HPC_KEY" "$HPC_LOGIN@$HPC_HOST"
```

В примере используется стандартная оболочка macOS `zsh`. Для Bash замените первые две строки на `read -rp "Логин СКЦ: " HPC_LOGIN` и `read -rp "Абсолютный путь к приватному ключу: " HPC_KEY`. Если SSH спрашивает отпечаток хоста при первом подключении, сверяйте его с данными администратора. Для подключения нужен приватный файл ключа, а для регистрации пары у СКЦ используется открытый файл с расширением `.pub`. [Руководство СКЦ](https://scc.spbstu.ru/userfiles/files/user_man_tornado_ps-short.pdf)

**СКЦ.** Проверьте вход, доступную очередь и конфигурацию.

```bash
hostname
pwd
sinfo -o '%P %a %l %D %c %m'
sinfo -p tornado -N -o '%N %P %a %c %t' | head -12
scontrol show partition tornado
srun --version
srun --mpi=list
srun --help | grep -- --exact
```

Далее используется CPU-раздел `tornado`. Если вам выдали другой раздел, подставьте его в `-p` и проверьте число CPU на узел. Если СКЦ требует явный аккаунт, добавляйте `-A ВАШ_АККАУНТ` к командам `salloc` и `sbatch`. GPU-раздел из присланного примера предназначен для CUDA. Эта лабораторная работает на CPU. [Документы СКЦ](https://scc.spbstu.ru/documents/)

## 2. Перенесите проект

**СКЦ.** Если кластеру доступен публичный GitHub, клонируйте репозиторий.

```bash
cd "$HOME"
git clone https://github.com/SemenovVasilii/Parallel-Programming-Practice.git parallel-programming-practice
cd "$HOME/parallel-programming-practice"
mkdir -p runs/slurm
```

**Mac.** Если GitHub недоступен с кластера или у вас локальная копия проекта, откройте второй Терминал либо выйдите из SSH командой `exit`. В локальном терминале определите переменные из шага 1. Перейдите в корень проекта, где лежит `Makefile`, и передайте архив исходников.

```bash
tar -czf /tmp/poisson-lab.tar.gz \
  --exclude='./.git' --exclude='./.venv' --exclude='./build' --exclude='./runs' \
  --exclude='./hpc-env.sh' --exclude='*/__pycache__' -C "$PWD" .
scp -o IdentitiesOnly=yes -i "$HPC_KEY" /tmp/poisson-lab.tar.gz "$HPC_LOGIN@$HPC_HOST:~/"
ssh -o IdentitiesOnly=yes -i "$HPC_KEY" "$HPC_LOGIN@$HPC_HOST"
```

**СКЦ.**

```bash
mkdir -p "$HOME/parallel-programming-practice"
tar -xzf "$HOME/poisson-lab.tar.gz" -C "$HOME/parallel-programming-practice"
cd "$HOME/parallel-programming-practice"
mkdir -p runs/slurm
```

## 3. Настройте GCC, MPI и Python

**СКЦ.** Посмотрите доступные модули. Их имена зависят от окружения и могут отличаться от примеров в документации.

```bash
module avail 2>&1 | grep -Ei 'gcc|openmpi|mpich|intel.*mpi|python|numpy|mpi4py'
module list
srun --mpi=list
cp -n slurm/hpc-env.example.sh hpc-env.sh
nano hpc-env.sh
```

В `hpc-env.sh` укажите только те имена модулей, которые вы увидели. Обычно нужны GCC с OpenMP, MPI, собранный для этого компилятора, и Python 3.8+. Последнее нужно в том числе для скриптов обработки. `MPI_TYPE` задаёт тип прямого запуска MPI из Slurm. Для совместимого Open MPI укажите доступный вариант `pmix` или `pmix_vN`. Если администратор указал совместимый `pmi2`, используйте его. `RANKS_PER_NODE=56` применяется, когда раздел действительно выделяет 56 логических CPU на узел. [Руководство Slurm по MPI](https://slurm.schedmd.com/mpi_guide.html)

Сначала проверьте, доступны ли NumPy и mpi4py уже после загрузки модулей.

```bash
source slurm/setup.sh
command -v gcc mpicc python3
gcc --version | head -1
mpicc -show
"$PYTHON" --version
"$PYTHON" -c 'import numpy, mpi4py; from mpi4py import MPI; print(numpy.__version__, mpi4py.__version__); print(MPI.Get_library_version())'
```

Если импорты работают и Python использует ту же MPI, что `mpicc`, переходите к шагу 4. Если пакетов нет, создайте виртуальное окружение на СКЦ. Установите NumPy и соберите mpi4py с загруженным компилятором MPI.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'numpy>=1.20'
MPICC="$(command -v mpicc)" .venv/bin/python -m pip install --no-binary=mpi4py 'mpi4py>=3.1'
```

После успешной установки добавьте строку `export PYTHON="$PWD/.venv/bin/python"` в `hpc-env.sh` и снова выполните `source slurm/setup.sh` и проверку импортов. Если установленная MPI слишком стара для mpi4py 4.x и нельзя выбрать более новый модуль, попробуйте сборку `mpi4py>=3.1,<4` и проверьте многопроцессный запуск из шага 4. При закрытом доступе к PyPI используйте модуль с готовыми пакетами или перенесите на СКЦ совместимые пакеты из рекомендованного СКЦ источника. Виртуальное окружение macOS на Linux не переносится. [Установка mpi4py](https://mpi4py.readthedocs.io/en/stable/install.html)

## 4. Выделите узел и запустите все четыре версии

Для скринкаста используйте интерактивный вариант. Вначале удобно пройти его один раз либо отправить пакетную проверку ниже.

**СКЦ.** Запросите 4 CPU на одном узле на 15 минут.

```bash
cd "$HOME/parallel-programming-practice"
salloc -p tornado -N 1 -n 4 -c 1 -t 00:15:00
```

Если увидите `Pending job allocation`, запрос стоит в очереди. В другом SSH-сеансе можно выполнить `squeue -u "$USER"`. После `Granted job allocation` появится оболочка выделения. Она может остаться на узле входа. Команда `srun` выполняет каждый шаг на вычислительном узле. [Команды salloc](https://slurm.schedmd.com/salloc.html) и [srun](https://slurm.schedmd.com/srun.html)

```bash
source slurm/setup.sh
printf 'Slurm job %s\n' "$SLURM_JOB_ID"
srun --exact -N 1 -n 1 -c 1 hostname
make -j4
```

На демонстрации вводите команды по одной, чтобы были видны команда и соответствующая строка результата.

```bash
bash scripts/launch.sh c-pthreads 4 --case quadratic --n 15 --iters 5000 --tol 1e-10
bash scripts/launch.sh c-mpi      4 --case quadratic --n 15 --iters 5000 --tol 1e-10
bash scripts/launch.sh python-mpi 4 --case quadratic --n 15 --iters 5000 --tol 1e-10
bash scripts/launch.sh c-openmp   4 --case quadratic --n 15 --iters 5000 --tol 1e-10
make test PYTHON="$PYTHON"
exit
```

В каждом JSON проверьте `workers: 4`, `state: "converged"`, `update_inf <= 1e-10`. В конце тестов должны появиться четыре строки `PASS` по реализациям и строка проверки порядка сходимости. `exit` завершает выделение и возвращает в оболочку входа. Если видите `Invalid MPI type`, подберите тип из `srun --mpi=list` и конфигурации загруженной MPI. Если каждый MPI-процесс выдаёт собственную строку с `workers: 1`, MPI была инициализирована несколькими отдельными приложениями. Проверьте библиотеку MPI и способ запуска до замеров.

**Пакетный вариант для репетиции.** Выполните его из обычного SSH-сеанса на узле входа. Для видео подойдёт и этот вариант, если показать строки запуска и результаты по мере их появления.

```bash
mkdir -p runs/slurm
JOB=$(sbatch --parsable -p tornado slurm/demo.sbatch)
JOB=${JOB%%;*}
printf 'Demo job: %s\n' "$JOB"
squeue -j "$JOB"
```

Когда Slurm создаст журнал, следите за выводом. `Ctrl+C` завершает только просмотр файла.

```bash
tail -f "runs/slurm/demo-$JOB.out"
sacct -j "$JOB" --format=JobID,State,ExitCode,Elapsed,NNodes,AllocCPUS
cat "runs/slurm/demo-$JOB.err"
```

## 5. Выполните серию на 48 потоках и 112 MPI-процессах

**СКЦ, узел входа.** После успешной демонстрации оставьте ту же сборку и окружение. Выполните из корня проекта. Сетка `2048 × 2048` и `300` итераций задают одинаковую работу для всех реализаций и уровней параллельности. По умолчанию для каждого значения `p` есть один прогрев и три измерения. Серия занимает 1280 вызовов решателя, поэтому перед полной серией можно проверить верхние границы и примерное время.

```bash
cd "$HOME/parallel-programming-practice"
source slurm/setup.sh
mkdir -p runs/slurm
LIMIT=$RANKS_PER_NODE
MPI_NODES=$(( (112 + LIMIT - 1) / LIMIT ))

sbatch -p tornado -t 00:15:00 -N 1 -n 1 -c 48 slurm/benchmark.sbatch \
  c-openmp --workers 1,48 --repeats 1 --warmups 0
sbatch -p tornado -t 00:15:00 -N "$MPI_NODES" -n 112 --ntasks-per-node="$LIMIT" -c 1 \
  slurm/benchmark.sbatch python-mpi --workers 1,112 --repeats 1 --warmups 0
```

Откройте журналы этих заданий и проверьте, что обе строки с нужными `p` записаны. Выберите лимит времени по скорости пилота и `sinfo`. Ниже задано 2 часа на задание. Если Slurm выделяет только по 28 CPU на узел, выставьте `RANKS_PER_NODE=28` в `hpc-env.sh` и перезагрузите его. Тогда для 112 MPI-процессов потребуется 4 узла. Для 48 потоков всё равно нужен один узел, на котором Slurm выделяет не менее 48 логических CPU. Если раздел выдаёт меньше, выберите доступный вам CPU-раздел с 48 CPU на узел или согласуйте конфигурацию с СКЦ. Машины с SMT могут дать 48 логических CPU на меньшем числе физических ядер.

**Полная серия.** Включите `--exclusive`, если ваш аккаунт допускает выделение целых узлов. Это уменьшает влияние чужих задач. Если квота допускает только разделяемые узлы, уберите этот флаг и укажите режим в отчёте. Команды ниже сохраняют номера заданий в переменных. Скопируйте их из строки `printf`, если закроете SSH-сеанс.

```bash
J_PT=$(sbatch --parsable --exclusive -p tornado -N 1 -n 1 -c 48 \
  slurm/benchmark.sbatch c-pthreads)
J_OMP=$(sbatch --parsable --exclusive -p tornado -N 1 -n 1 -c 48 \
  slurm/benchmark.sbatch c-openmp)
J_CMPI=$(sbatch --parsable --exclusive -p tornado -N "$MPI_NODES" -n 112 --ntasks-per-node="$LIMIT" -c 1 \
  slurm/benchmark.sbatch c-mpi)
J_PYMPI=$(sbatch --parsable --exclusive -p tornado -N "$MPI_NODES" -n 112 --ntasks-per-node="$LIMIT" -c 1 \
  slurm/benchmark.sbatch python-mpi)
J_PT=${J_PT%%;*}; J_OMP=${J_OMP%%;*}; J_CMPI=${J_CMPI%%;*}; J_PYMPI=${J_PYMPI%%;*}
printf 'pthreads=%s OpenMP=%s C+MPI=%s Python+MPI=%s\n' "$J_PT" "$J_OMP" "$J_CMPI" "$J_PYMPI"
```

В MPI-серии шаг запрашивает один узел до `LIMIT` рангов и добавляет узлы по мере роста `p`. При `LIMIT=56` переход происходит между 56 и 57 рангами. Проверить число узлов у шагов можно в `sacct` без флага `-X`. [Команда sbatch](https://slurm.schedmd.com/sbatch.html)

```bash
squeue -u "$USER"
scontrol show job "$J_PYMPI"
tail -f "runs/slurm/bench-$J_PYMPI.out"
sacct -X -j "$J_PT,$J_OMP,$J_CMPI,$J_PYMPI" --format=JobID,JobName%18,State,ExitCode,Elapsed,NNodes,AllocCPUS
sacct -j "$J_PYMPI" --format=JobID,State,Elapsed,NNodes,AllocCPUS | tail -15
```

- `PENDING` означает ожидание ресурсов. Столбец `NODELIST(REASON)` показывает причину.
- `COMPLETED` и `ExitCode 0:0` означают успех. Для каждого задания появится готовый CSV.
- `FAILED` или `TIMEOUT` требуют просмотра `runs/slurm/bench-ID.err` и последних строк `.out`. Уже записанные строки остаются в `runs/raw/*.partial.csv`.
- Для дозапуска укажите диапазон, например `python-mpi --workers 80-112` после `slurm/benchmark.sbatch`. Начинайте с первого `p`, для которого нет трёх измерений. При анализе объедините завершённые конфигурации из частичного файла и результаты дозапуска. Если пересняли один `p` целиком, удалите из копии частичного CSV его неполную группу перед объединением, чтобы число повторов было сравнимым.
- Для отмены своего конкретного задания выполните `scancel ID`. Не запускайте рабочую серию вне Slurm. [Справочник команд Slurm](https://slurm.schedmd.com/quickstart.html)

## 6. Соберите таблицу и графики

**СКЦ.** Укажите только номера четырёх полных серий или передайте отдельные файлы после дозапуска. Пилотные CSV оставьте отдельно.

```bash
"$PYTHON" scripts/analyze.py \
  "runs/raw/c-pthreads-$J_PT.csv" "runs/raw/c-openmp-$J_OMP.csv" \
  "runs/raw/c-mpi-$J_CMPI.csv" "runs/raw/python-mpi-$J_PYMPI.csv" \
  --expect-full --min-repeats 3 --out runs/summary
tail -8 runs/summary/summary.md
```

Успешный вывод сообщает о **320 конфигурациях**. Будут созданы `summary.csv` и `summary.md`. Для локального копирования выйдите из SSH или используйте второе окно Терминала с переменными из шага 1.

```bash
mkdir -p cluster-results
scp -o IdentitiesOnly=yes -i "$HPC_KEY" -r \
  "$HPC_LOGIN@$HPC_HOST:~/parallel-programming-practice/runs/summary" cluster-results/
scp -o IdentitiesOnly=yes -i "$HPC_KEY" -r \
  "$HPC_LOGIN@$HPC_HOST:~/parallel-programming-practice/runs/raw" cluster-results/
```

График создаётся тем же анализатором с `--plot` при наличии Matplotlib. Если строите на Mac, перейдите в корень локальной копии проекта и передайте скачанные четыре CSV по именам. В примере их нужно заменить фактическими.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'matplotlib>=3.6'
.venv/bin/python scripts/analyze.py cluster-results/raw/c-pthreads-ID1.csv \
  cluster-results/raw/c-openmp-ID2.csv cluster-results/raw/c-mpi-ID3.csv \
  cluster-results/raw/python-mpi-ID4.csv --expect-full --min-repeats 3 \
  --plot --out cluster-results/summary
```

Для сдачи положите проверенные публичные CSV, отчёт и график в `results/cluster/`. Добавьте в [REPORT.md](REPORT.md) фактические параметры окружения, четыре лучших `p`, результаты для `p=48/112` и эффект пересечения границы одного узла. Сравните медианы и диапазоны повторов. `runs/` остаётся рабочей папкой, а публикуемые файлы выбираются явно из `results/`.

## 7. Запишите скринкаст на Mac

1. **До записи.** Проверьте демонстрацию хотя бы один раз. Подключитесь по SSH, откройте каталог проекта и заранее запросите выделение из шага 4. Дождитесь `Granted job allocation`. При записи экрана используйте крупный шрифт терминала, закройте остальные окна и уберите из области записи данные входа.
2. **0:00–0:30.** Нажмите `Shift + Command + 5` → «Запись выбранной области» → «Параметры» → выберите микрофон и папку сохранения → «Запись». Назовите вариант 15, уравнение Пуассона с условиями Дирихле, пятиузловую схему и метод Якоби. Покажите номер задания и результат `srun … hostname`.
3. **0:30–2:15.** Выполните `make -j4` и запустите четыре команды из шага 4 по одной. Для каждой назовите модель параллелизма и покажите `workers`, `iterations`, `state`, `residual_inf` и `error_inf`. Число 4 здесь означает потоки или MPI-ранги в зависимости от реализации.
4. **2:15–3:00.** Запустите `make test PYTHON="$PYTHON"`. Покажите все строки `PASS` и поясните, что сравниваются сетки с допустимой погрешностью.
5. **После полной серии.** Если она ещё в очереди, остановите первый фрагмент. После завершения серии запишите второй. Покажите `sacct`, готовые CSV и `summary.md` либо график. Назовите максимальное ускорение каждой реализации, эффективность на 48/112 и изменение времени при переходе MPI на несколько узлов.
6. **Сохранение.** Остановите запись кнопкой в строке меню. Просмотрите оба фрагмента и убедитесь, что результаты читаются и микрофон слышен. Если нужен один файл, объедините фрагменты в редакторе. Сдайте запись в формате `.mov` или экспортируйте в формат, который принимает преподаватель. [Запись экрана на Mac](https://support.apple.com/en-us/102618)

Пример финальной реплики после замеров. «Для ускорения я делю медиану времени на одном исполнителе на медиану при p исполнителях. Для эффективности делю ускорение на p. Лучшее время у каждой версии получилось при следующих значениях … При переходе MPI на несколько узлов время изменилось …».
