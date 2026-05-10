python main.py \
--model lstm \
--dropout 0.3 \
--stride 32 \
--epochs 80 \
--patience 20 \
--checkpoint-path lstm_best.pt \
--loss-plot lstm_loss_curve.png \
--allowed-line-lengths 5,7 \
--allowed-forms 4,8 \
--target-line-length 5 \
--target-form 4


# python main.py \
# --model transformer \
# --ff-dim 128 \
# --dropout 0.4 \
# --stride 32 \
# --epochs 80 \
# --patience 30 \
# --checkpoint-path transformer_best.pt \
# --loss-plot transformer_loss_curve.png \
# --allowed-line-lengths 5,7 \
# --allowed-forms 4,8 \
# --target-line-length 5 \
# --target-form 4

