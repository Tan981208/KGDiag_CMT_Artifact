$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
python -B "$root\main_scripts\train_stp_transformer_ad_swat.py" `
  --file_path "$root\data\swat_a12\swat2026_a12_project9.csv" `
  --train_row_start 0 --train_row_end 1024 `
  --test_row_start 1024 --test_row_end 1536 `
  --feature_col_start 1 --feature_col_end 87 `
  --kg_dir "$root\data\swat_a12\kg" `
  --work_dir "$root\runs\smoke_swat_a12_kgdiag_cpu" `
  --device cpu --epochs 1 --patience 1 --batch_size 8 `
  --win_size 32 --d_model 32 --n_heads 4 --e_layers 1 --d_ff 64 `
  --skip_plots --skip_attribution
