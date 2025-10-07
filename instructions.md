This repository corresponds a research paper on sound based industrial anomaly detection. Your objective is to develop a novel technique inspired by advanced signal processing to beat the baseline methods of Log-Mel and TFSTgram on task performance while having <10M parameters. Current attempts have failed (Experiment 02 in ./src and correspoinding files in ./results/experiment_02).
Your objective is to pivot and try a new signal processing inspired model.


<tasks>
1. Read and understand project using LLM_CONTEXT.md
2. Read and understand ./src/experiment_01.py and results in ./results to understand the baselines we are trying to beat
3. Read and understand ./src/experiment_02.py and corresponding results in ./results to understand why our first attempt failed by miles
4. Deliverate and design a new signal processing based model that will outperform TFSTgram and Logmel (Justify why it will)
5. As an AI research veteran, identify why the above design won't beat Logmel (Be brutally honest and constructive)
6. Address the above concerns and refine model logically without over engineering
7. Test out the model training for 5 epochs (Gather valuable information during this short training other than eval acuracy because that wont move much)
8. Refine the model based on said insights. LogMel reaches 2.55403 training loss in 5 epochs, this should be your benchmark
9. Rerun model for 5 epochs and see if there are improvements (again, valid accuracy is not a good metric)
10. Let me know when you feel like the model will  do good

<tasks>

<coding_guidelines>
0. Be patient with commands, set timeout to 1 hour or more
1. python files in src (Run code from root though. So for e.g. `CUDA_VISIBLE_DEVICES=1 source env/bin/activate && python3 src/experiment_01.py`)
2. Always activate virtual env `source env/bin/activate`
3. Always use `CUDA_VISIBLE_DEVICES=1 before running code`
4. ./data stores input data (datasets) that are predownloaded and ./cache stores data that are downloaded by the code (e.g. CIFAR10 via torch dataloaders)
5. ./results stores outputs (inlcuding logs)
6. When installing new libraries add to ./requirements.txt
7. Update all necessary context for the next developer into LLM_CONTEXT.md. This must be word efficinet. Use short simple sentences for each update.
8. Main experiment code in ./src/ should contain a subfolder in ./results with the same suffix for clean organization. 
9. Reusable code that you think could benefit future experiments (Only if strongly so) should be in ./src/utils
10. Keep the number of files created short (clean repo). This also means modify files in place wherever you can instead of creating new ones

</coding_guidelines>

P.S Modify experiment_02.py instead of creating a new file (even though this will be a new model)
