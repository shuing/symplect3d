# Render one sequence on several machines

`scripts/farm.py` splits a sequence into jobs, and any number of computers render them through a folder that they share. A fast machine does more of the jobs than a slow one, a machine may join or leave at any time, and the frames have the bytes that one machine alone would write. It needs Python 3.10+ with only the standard library, the renderer on every machine and a folder that all of them can write to. There is no server, no open port and no account.

This is a proof of concept for [#66](https://github.com/tuzuminami/symplect3d/issues/66). It was tested with several processes on one Mac, also through two folders that Syncthing kept equal. It was **not** run on separate machines or on a network share. On Linux only its tests run, with a stand-in for the renderer, and on Windows not even those. Try it on a short sequence first.

## Use it

Every machine needs the same version of the renderer, built from the same commit. One machine writes the list of jobs, the manifest, into the shared folder:

```bash
cargo build --release --locked
python3 scripts/farm.py plan --binary target/release/symplect3d --scene sunset_pole_clouds \
  --width 1920 --height 1080 --samples 4 --frames 240 --out /Volumes/farm/shot.json
```

Then every machine works on it until nothing is left. Start a worker whenever a machine is free and stop it with Ctrl-C when you need the machine. It gives its job back.

```bash
python3 scripts/farm.py work /Volumes/farm/shot.json --folder /Volumes/farm \
  --binary target/release/symplect3d
```

Any machine can follow the progress and, when the workers have ended, check the results and collect the frames:

```bash
python3 scripts/farm.py status /Volumes/farm/shot.json --folder /Volumes/farm
python3 scripts/farm.py check /Volumes/farm/shot.json --folder /Volumes/farm
python3 scripts/farm.py join /Volumes/farm/shot.json --folder /Volumes/farm --out out/shot
```

`join` writes the file names of `symplect3d render`, for example `out/shot/beauty_0017.png`, so the commands of the [guide](guide.md) for video files work on them. `plan --help` and the help of the other commands list all options. The ones that matter most:

| Option | Meaning |
| --- | --- |
| `plan --bands N` | Split every frame into N jobs, each a band of the full width. `join` puts them together. |
| `plan --attempts N` | How often a job may fail before it is skipped, 3 by default. |
| `work --threads N` | Threads of the renderer, all by default. Leave some free on a machine that you use. |
| `work --timeout S` | Stop a render after S seconds, even while the shared folder hangs, and count it as failed. This includes the reference region. `check --again` has the same option. |
| `work --beat S` | Seconds between two signs of life, 30 by default. A worker that misses six of them loses its job to another one. |
| `check --again SHARE` | Render a share of every worker's jobs a second time and compare. |
| `check --retry` | Also return the jobs that failed for good. |
| `status --json` | The same numbers for a script. |

Exit code 0 means success, 1 that a job, a check or the renderer failed, and 2 that the arguments, the manifest or the folder are not acceptable.

### Two Macs

Share a folder on one Mac under System Settings > General > Sharing > File Sharing, with write access for the other. On the other choose Go > Connect to Server in the Finder and enter `smb://` and the name of the first. The folder then has another path on each machine, for example `/Users/Shared/farm` and `/Volumes/farm`. That is fine, because the manifest contains no path. Run `work` behind `caffeinate -i`, or a Mac without a user goes to sleep.

### A Mac and a Linux computer

Mount the share of the Mac on Linux, for example with `sudo mount -t cifs //mac.local/farm /mnt/farm -o username=NAME,uid=$(id -u)`, or export a folder from Linux with NFS version 3 or later or with Samba. With NFS the users of both machines need the same numeric ID, or a common group and `chmod g+ws` on the folder. The queue gets the same rights as the folder, whatever your `umask`. Build the renderer on each machine. Both builds must give the same bits, and each worker tests that on a small region before it takes its first job. With version 0.1.3, one Mac and one Linux machine gave [identical PNG files](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/README.md#verified-on-macos--apple-silicon--2026-12-28-jst).

`nohup python3 scripts/farm.py work … &` goes on after the terminal has closed.

## How it works

**The manifest** is a JSON file with the settings, the version of the renderer, a reference region with its hashes, and one line per job. The same arguments give the same bytes. It does not list the names of the output files, unlike the proposal in #66. The script derives them from the frame numbers, so nobody can point a job at another file.

**The queue** is a folder `farm-<hash of the manifest>` inside the shared one. A changed manifest is a new queue, so results of other settings never mix. The names of the marks tell the state of each job, together with whether a `done` is a file or a folder. Nobody has to open them for that.

| File | Meaning |
| --- | --- |
| `marks/f0017y0000.1.claim` | A worker renders the job of frame 17 that starts at row 0. This is the first attempt. |
| `marks/f0017y0000.1.done` | A file means that the results are complete, and holds the size and SHA-256 of each. A folder means that the attempt was given up and can never have a result, whichever other marks are visible. |
| `marks/f0017y0000.1.failed` | The renderer failed, or the worker gave no sign of life. Holds the reason. |
| `marks/f0017y0000.1.released` | The worker was stopped and gave the job back. |
| `marks/f0017y0000.1.returned` | `check` found a problem. This attempt and those before it are void. |
| `results/f0017y0000.1.beauty.png` | One of the results. |

**One owner.** A worker takes a job by creating the claim, which fails if the file exists. Everyone else goes on with another job. No claim is ever removed or taken from its owner. A job that has to be done again goes on under the next attempt number instead, so a worker that was only slow cannot delete or overwrite the marks of the one that replaced it.

**One result.** Before a worker starts the next attempt, it creates a folder with the name of the `done` mark of the one before. If that result is there already, this fails and the job is done. Otherwise the old worker cannot publish any more, because a file cannot replace a folder. POSIX, NFS and Windows all define it that way, so one of the two comes first, however late the other is. The old worker finds the folder at its next beat and stops. So a job never has two results that count, and one that `check` has accepted stays until `check` itself returns it. A worker that was only slow can still finish its job as long as nobody else has taken it.

**No common clock.** The owner changes the content of its claim with every beat. The others remember when *they* last saw it change, on their own clock, and give the job to somebody else after six beats without a change. Times from another machine and the dates of files are never used, so wrong clocks do no harm.

**Whole files.** The renderer writes into a private temporary directory. The worker copies each file into the shared folder under a temporary name, flushes it and renames it, so a result with its final name is complete. The `done` mark comes last, when all results of the job are there.

**Same bits.** `plan` renders a narrow column in the middle of the first frame and stores its hashes. A worker renders the same column first, and again when the program changes while it runs. It takes no job if the version or a single bit is different. This is a sample. A machine that is wrong only elsewhere is found by `check --again`, if you run it on another machine.

**Bands.** The renderer draws a region with the same pixels as the whole frame. `join` puts the rows of the bands into one PNG and only rewrites the filter of the first row of each band. The pixels are those of a frame that was never split. The file is compressed differently, so its bytes are not. Only one band is in memory at a time. The QA report of a band covers that band. `join` writes no report for a frame of several bands, because `geometry_hash` of the frame cannot be computed from them.

## Machines of different speed

Nobody has to measure or enter a speed. Each worker takes the next job when it is free, so one that is twice as fast does twice as many. What remains is the end. When no job is left, the fast machine waits for the last one of the slow machine, which takes at most as long as one job there.

Bands make the jobs shorter, and with them this wait. They also let several machines work on a single large image. In return every job starts the renderer, builds the scene and writes its files. That took 6 to 8 ms per job in the [measurements](#measurements) below, and 0.16 s more for a scene that builds a mesh. On a network the files take longer, which was not measured. So use whole frames for a long sequence and bands for a few heavy frames or one large image, with jobs of a few seconds or more.

Workers that wait look for jobs every two seconds or more often.

`status` estimates the remaining time from the speed that the active workers have measured so far. It is an estimate: it does not know that some frames take longer than others.

## When something goes wrong

| Event | What happens |
| --- | --- |
| A worker is killed, crashes or loses its network | Its claim stops changing. After six beats, three minutes by default, another worker marks the attempt as failed and the job is free again. Workers look at the claims between jobs and while they wait, so this can take up to two of their jobs longer. |
| A machine sleeps and wakes up | The same, and its worker goes on with the old render when the machine wakes up. The result counts if nobody has taken the job in the meantime. Otherwise the worker stops at its next beat. |
| Ctrl-C, `SIGTERM` or a closed terminal | The worker stops its renderer and gives the job back at once. This does not count as a failure. |
| The renderer fails or its QA does not pass | The job is tried again after the others, by default three times in all. Then it is skipped, `status` shows the reason and `work` ends with exit code 1. `check --retry` returns such jobs to the queue. The attempt numbers of a job end at 999,999. |
| Five different jobs in a row fail on one machine | That worker stops, because the machine may be the cause, for example a full disk. Otherwise it would use up the attempts of every job. |
| The shared folder does not answer | The worker tries again for about 20 seconds and then ends with exit code 1. No job is blamed, and none counts as done because of an error. Start it again. Some network mounts hang instead of reporting an error. Then the worker waits until the folder answers, but `--timeout` still stops the renderer. |
| Every worker is gone | Nothing is lost. Start one again. Claims that were left behind become free after three minutes. |
| A result is damaged later | `check` compares every file with its hash and returns the job to the queue. Run `work` and `check` again. `join` makes the same comparison and never gives a damaged frame its final name. |
| Two workers render the same job | This costs time and nothing else, because only one of the results counts. It happens when a slow worker seemed to be gone, and with [sync tools](#folders-of-a-sync-tool). |

A worker that dies cannot clean up. Its renderer finishes the current job, a directory `farm-…` stays in the temporary directory of that machine, and a file `~….tmp` can stay in the shared folder. Nobody reads these files. Delete them when no worker runs.

### Folders of a sync tool

Instead of a network share, a tool such as Syncthing can keep the folder equal on every machine. This works, but every mark arrives late. Two machines can create the same claim before they see each other's. The tool keeps one of them, and the other worker notices at its next beat and stops. If the job ends before that, it was rendered twice, with the same bytes.

How often that happens depends on the delay of the tool (`fsWatcherDelayS` in Syncthing), the beat and the length of the jobs. Syncthing holds back a file that keeps changing for up to a minute. If a claim changes while it is copied, the copy fails, and it can take another minute until the next try. These are two workers on one Mac, each in its own folder, with Syncthing 2.2.0 between them:

| Delay | Beat | A job takes | Rendered twice |
| --- | --- | --- | --- |
| 1 s | 1 s | 2 s on one, 4 s on the other | 16 of 32 jobs |
| 1 s | 1 s | the same, and one worker is killed | 14 of 30 jobs |
| 10 s, the default | 10 s | 4 s and 8 s | 3 of 30 jobs |
| 10 s | 10 s | 40 s and 50 s | 1 of 20 jobs, two runs |
| 10 s | 30 s, the default | 40 s and 50 s | 0 of 20 jobs, two runs |
| 10 s | 60 s | 40 s and 50 s | 1 of 10 jobs |

Every time both folders became equal, `check` found nothing wrong and the frames had the pixels of a single process. With a delay and a beat of 10 s, five of ten claims looked dead on the other side. With a beat of 20 or 30 s none did.

The table was measured before workers closed an attempt with a folder. After that change the second row was repeated: 8 of 30 jobs were rendered twice, with the same outcome. In 80 more jobs, a late result on one side met the folder that closed its attempt on the other. Syncthing kept the file 40 times and the folder 40 times, both sides became equal, and the next attempt decided about the job on both.

So choose jobs of a minute or more, and a beat that is at least twice the delay of the tool but shorter than a job. Run `check` and `join` only when the workers have ended and everything has arrived. Before that, a file that is still missing looks like a damaged one, and an attempt of another machine can still replace a result that `check` has accepted. The tool leaves copies with `sync-conflict` in their names, which the script ignores.

## Manifests and folders from other people

A manifest cannot run a command. It holds numbers and three checked words, and the script turns them into one fixed form of `symplect3d render`. It refuses unknown and repeated fields, values beyond the limits of the renderer, gaps or overlaps between bands, more than 100,000 jobs and files larger than 32 MiB. The path of the renderer and that of the folder come from your own command line.

Before each write below the shared folder, the script looks for symbolic links, hard links and Windows junctions in its way and does not write through those that it finds. It reads results in pieces of 1 MiB and refuses one that is larger than an image of its size can be, so a wrong file cannot fill the memory.

This does not make the other people trustworthy:

- A manifest within the limits can still ask for years of work. Look at the size, the samples and the number of jobs before you start, and use `--timeout`.
- Whoever can write to the folder can replace a result together with its hash. Only `check --again` finds that, and only in the jobs it renders again.
- Looking for a link and writing are two steps. Whoever can write to the folder can replace `marks` or `results` by a link between them. The worker then creates files and folders in another place, or replaces files there, with the names of marks and results and with the rights of your user. The script does not prevent this, so share the folder only with people whom you trust that far.
- The marks contain the operating system, the processor and a random number for each worker, but no user or host name. The mark of a failed job contains the last lines that the renderer wrote, which can include a path. Look at them before you pass a folder on.

## Scenes with a simulation

A frame of the built-in scenes depends only on its number. A simulation is different, because each step needs the one before. Simulate once and save the state of every frame, then any machine can draw any frame. [`examples/saved_states.rs`](../examples/saved_states.rs) shows this with a sheet of silk that falls onto a ball:

```bash
cargo build --release --locked --example saved_states
export SAVED_STATES=/Volumes/farm/silk-states
target/release/examples/saved_states simulate 60
python3 scripts/farm.py plan --binary target/release/examples/saved_states --scene saved_states \
  --width 1280 --height 720 --samples 4 --frames 60 --out /Volumes/farm/silk.json
```

Then run `work` on every machine with this program as `--binary` and with `SAVED_STATES` set to its own path of the states. Let `simulate` finish first. A frame without its state counts as a failure.

- The positions and velocities are the whole state of `Cloth`. A sheet that is restored from them goes on with the same bits as one that was never saved, from any frame. `simulate` uses this to go on where it was stopped.
- A file repeats the version and every setting of the simulation in its first line and ends with a hash. A file of another version, size, frame or setting is refused, and so is a damaged one. Of a file that is too long, only one byte too many is read.
- Keep the states where only people whom you trust can write. The hash finds damage, but no forgery. A link or a pipe in place of a state is refused before it is opened. Somebody could still put one there between these two steps, and a frame that waits for a pipe ends only with `--timeout`.
- `simulate` writes each state under a temporary name that did not exist before and then renames it. If it is killed, a file `….part` can stay. Nobody reads it.
- The place of the states is a variable, because the script passes nothing to a renderer but the fixed arguments.
- Do the same for your own scene if the whole state can be read and put back. `Cloth` allows that, because its positions and velocities are public. `RigidWorld` and `FluidGrid` do not yet: the first keeps `f64` values but gives and takes `f32`, and the second has no way to put a state back.

## Measurements

Everything ran on one Mac (M3 Pro, 18 GB) with a folder on its own disk. The renderer was version 0.1.3 and the scene `sunset_pole_clouds` at 1280×720 with both passes: 24 frames with 4 samples, and 4 heavy frames with 24 samples. The threads add up to six in every row, so the table shows what the script costs and how it divides the work, **not** how much faster several machines are. That was not measured, and neither was any network.

The script changed after these runs: a worker now closes the attempt before its own, and files are read in pieces. The runs were not repeated, but the version of the table and the final one took turns in twelve runs with 60 small frames each. A job took 6.7 ms with either.

| Jobs | Workers | Time | Against one process | Longest wait at the end |
| --- | --- | --- | --- | --- |
| 24 frames, no script | 1 process with 6 threads | 6.03 s | | |
| 24 frames, no script | the same again | 6.03 s | +0.0% (−1.2 to +1.3) | |
| 24 frames | 1 worker with 6 threads | 6.23 s | +3.1% (+2.5 to +4.1) | |
| 24 frames | 2 workers with 4 and 2 | 6.15 s | +1.6% (−0.3 to +3.9) | 0.24 s |
| 24 frames | 3 workers with 3, 2 and 1 | 6.22 s | +2.5% (+0.3 to +7.3) | 0.51 s |
| 96 bands | 1 worker with 6 threads | 6.56 s | +9.5% (+7.8 to +10.1) | |
| 96 bands | 2 workers with 4 and 2 | 6.24 s | +4.0% (+2.5 to +5.2) | 0.11 s |
| 96 bands | 3 workers with 3, 2 and 1 | 6.15 s | +2.6% (+1.1 to +4.2) | 0.17 s |
| 4 frames, no script | 1 process with 6 threads | 6.69 s | | |
| 4 frames, no script | the same again | 6.66 s | −0.2% (−3.1 to +0.2) | |
| 4 frames | 3 workers with 3, 2 and 1 | 9.40 s | +39.0% (+33.4 to +42.0) | 4.31 s |
| 16 bands | 3 workers with 3, 2 and 1 | 7.18 s | +6.1% (+2.4 to +9.8) | 0.78 s |

The times are medians of 12 runs that alternated between the rows, up to the last result. The differences are medians within each round, with the quartiles in parentheses. The last column is the time that the first worker without a job waited for the last result.

- **Shares.** The workers with 3, 2 and 1 threads rendered 12, 8 and 4 of the 24 frames.
- **Frames or bands.** With several workers, the long sequence took about the same time either way. For the four heavy frames, bands cut the wait at the end from 4.3 s to 0.8 s.
- **Cost of a job.** One worker took 6 to 8 ms longer per job than the run without the script. The renderer needs 3 to 4 ms of that to start, and the claim, the copies and the marks take 2 to 3 ms. With `--timeout` on macOS or Linux, Python before 3.15 looks for the end of a render only every 50 ms, which adds about 30 ms.
- **Start and end.** The first claim came after 0.05 to 0.10 s, because each worker renders the reference region first. The last worker ended up to 2 s after the last result, because a worker that waits looks for jobs only every two seconds.
- **Long lists.** A worker reads the names of all marks before each job. That took 3 ms with 1,000 jobs, 30 ms with 10,000 and 0.5 s with 100,000.
- **Saved states.** With version 0.2.0, to compute and save the 60 states of the sheet took 0.23 s, and to read and check them 22 ms. Each has 222 kB. With six threads, a frame at 1280×720 with 4 samples took 0.29 s, and a region of only 8×8 pixels 0.16 s.

## What does not exist yet

- **Finding workers.** You start `work` on every machine by hand or over SSH. Machines could announce themselves with DNS-SD, but a program that starts work on request needs authentication first.
- **A network service.** Everything that touches the queue is in the class `Folder`: create a file unless it exists, replace a file, close an attempt, list and read. A small HTTP server with these five operations could take its place, for machines without a common folder. The attempts and the marks would stay as they are.
- **Authentication.** The rights of the shared folder decide who takes part. A signature on the manifest would prove who asks for the work, and one key per machine to sign the `done` marks would prove who did it.
- **A shared cache.** A changed manifest starts an empty queue, even if most of its frames were rendered before. A cache could store each result under the hash of the arguments of its job, the version of the renderer and the hashes of the reference region. The version alone is not enough, since two development builds can share it.
- **Rendering the last jobs twice.** A fast machine without a job could start on one that a slow machine still renders, and the first result would count. The results have the same bytes, so this would be safe. Today a new attempt ends the one before it, so two attempts that run side by side need a mark of their own.
- **Other outputs.** Sound takes one machine a moment, so there are no jobs for `symplect3d audio`. Motion vectors are not supported.
