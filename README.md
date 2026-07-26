data creation= python dataset/generate_dataset.py --words data/words.txt --fonts data/Fonts --output data/generated --samples-per-word 12

split= python split_dataset.py --output data/split --train-ratio 0.85 --val-ratio 0.05 --test-ratio 0.10