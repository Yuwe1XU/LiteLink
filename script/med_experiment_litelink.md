# LiteLink Medical Experiment (MedIngram via DRKG)

This repository now supports a medical inductive dataset class: `MedIngram`.

## 1) Prepare DRKG into Ingram-style files

Input must be a triple file in one of these formats per line:
- `head<TAB>relation<TAB>tail`
- `head relation tail`

Option A (auto download DRKG):

```bash
python script/prepare_med_ingram.py \
  --auto_download_drkg \
  --output_root /path/to/ProLINK \
  --dataset_name MedIngram \
  --versions 25,50,75,100 \
  --seed 1024
```

Option B (use your own local DRKG file):

```bash
python script/prepare_med_ingram.py \
  --input_triples /path/to/drkg.tsv \
  --output_root /path/to/ProLINK \
  --dataset_name MedIngram \
  --versions 25,50,75,100 \
  --seed 1024
```

This creates:
- `ingram/med/{25,50,75,100}/raw/{transductive_train,inference_graph,inf_valid,inf_test}.txt`
- `ingram_fewshot_ds/MedIngram_{version}-{1shot|3shot}-{v1|v2|v3}.json`
- `llmoutput/DRKG-r2t.txt`
- `llmoutput/DRKG-r2example.json`

## 2) Generate LLM relation-type outputs for DRKG

```bash
python script/llm_relgraph.py -l gpt-4 --file_names DRKG
```

Expected output files (for each prompt mode and output mode):
- `llmoutput/DRKG-r2t-gpt4-des-fixed.json`
- `llmoutput/DRKG-r2t-gpt4-exp_1-fixed.json`
- `llmoutput/DRKG-r2t-gpt4-d&e_1-fixed.json`
- ... (`refer` / `free` variants)

## 3) Run LiteLink medical experiment

Use the same config style as existing inductive experiments:

```bash
python script/run_fewshot.py \
  -c config/inductive/inference.yaml \
  --gpus [0] \
  --ckpt ckpts/ultra_3g.pth \
  -d MedIngram:100 \
  --fewshot_root ../ingram_fewshot_ds \
  --llm_root ../llmoutput \
  --llm_models gpt4 \
  --input_modes d&e_1 \
  --output_modes refer \
  --ds_versions v1,v2,v3 \
  --k_shots 3shot,1shot,0shot \
  --calib_modes calib_1
```

## 4) Minimal ablation mapping for paper writing

- `ULTRA`: run `run_fewshot.py` with `--use_prompt_graph 0 --use_support_expansion 0`
- `ULTRA + LLM Prompt Graph`: run `run_fewshot.py` with `--use_prompt_graph 1 --use_support_expansion 0`
- `ULTRA + LLM Prompt Graph + Few-shot Support Expansion`: run `run_fewshot.py` with `--use_prompt_graph 1 --use_support_expansion 1`

`LiteLink` name can be used in writing as the simplified variant.
