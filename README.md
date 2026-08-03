2026-08-03 11:31:21 [INFO] Using device: cpu
2026-08-03 11:31:21 [INFO] Loaded 5937 samples from data\split\test\labels.csv
2026-08-03 11:34:10 [INFO] Evaluated 5937 test samples
2026-08-03 11:34:10 [INFO] Word accuracy (exact match): 0.7352 (4365/5937)
2026-08-03 11:34:10 [INFO] Character Error Rate (CER): 0.0840
2026-08-03 11:34:10 [INFO] Wrote 1572 mismatches to data\split\test\mismatches.csv
===== Mismatch Analysis =====
Total mismatches analyzed: 1572

Off by exactly 1 character: 540 (34.4%)
Off by exactly 2 characters: 317 (20.2%)
Off by 3+ characters: 715 (45.5%)

Mismatches by ground-truth word length:
  long (7+ chars): 1101 (70.0%)
  medium (4-6 chars): 406 (25.8%)
  short (<=3 chars): 65 (4.1%)

Top 20 character substitutions (predicted -> actual):
  'म' -> 'ग': 39 times
  'ल' -> 'ा': 30 times
  'स' -> 'र': 28 times
  'े' -> 'ो': 23 times
  'क' -> 'ा': 21 times
  'ल' -> 'न': 21 times
  'ो' -> 'े': 21 times
  'प' -> 'य': 19 times
  'स' -> 'ा': 18 times
  'स' -> 'म': 18 times
  'प' -> 'ष': 16 times
  'क' -> 'र': 16 times
  'घ' -> 'ब': 16 times
  'ल' -> 'र': 15 times
  'प' -> 'ध': 15 times
  'ा' -> 'ग': 15 times
  'म' -> 'भ': 14 times
  'ी' -> 'ो': 14 times
  'र' -> 'ा': 13 times
  '्' -> 'र': 13 times

Top 20 extra (hallucinated) characters:
  'ा': 28 times
  'प': 25 times
  '्': 17 times
  'र': 16 times
  'स': 13 times
  'ख': 11 times
  'क': 10 times
  'ि': 7 times
  'व': 7 times
  'घ': 6 times
  'म': 6 times
  'ल': 6 times
  'त': 5 times
  'ब': 5 times
  'ो': 5 times
  'ी': 5 times
  'भ': 4 times
  'ह': 4 times
  'ै': 4 times
  'ट': 3 times

Top 20 missing (dropped) characters:
  'ा': 219 times
  '्': 149 times
  'र': 143 times
  'न': 123 times
  'व': 76 times
  'स': 73 times
  'त': 72 times
  'य': 71 times
  'प': 63 times
  'म': 53 times
  'क': 52 times
  'ग': 51 times
  'ह': 48 times
  'द': 48 times
  'ड': 46 times
  'ि': 45 times
  'ब': 45 times
  'ज': 42 times
  'े': 37 times
  'ल': 34 times

Closest near-misses (smallest edit distance first), showing up to 20:
  distance=1 | predicted: 'अम्बिकताल' | ground truth: 'अम्बिकाताल'
  distance=1 | predicted: 'शिवकँडा' | ground truth: 'शिवकाँडा'
  distance=1 | predicted: 'शिवकडाँडा' | ground truth: 'शिवकाँडा'
  distance=1 | predicted: 'इमकगृह' | ground truth: 'दमकगृह'
  distance=1 | predicted: 'सक्षता' | ground truth: 'अक्षता'
  distance=1 | predicted: 'चुनावगर' | ground truth: 'चुनावनगर'
  distance=1 | predicted: 'चुनावनर' | ground truth: 'चुनावनगर'
  distance=1 | predicted: 'पत्रिकाव्यवसलय' | ground truth: 'पत्रिकाव्यवसाय'
  distance=1 | predicted: 'पत्रकाव्यवसाय' | ground truth: 'पत्रिकाव्यवसाय'
  distance=1 | predicted: 'गीतागाउँ' | ground truth: 'गीतगाउँ'
  distance=1 | predicted: 'आटो' | ground truth: 'अटो'
  distance=1 | predicted: 'झटो' | ground truth: 'अटो'
  distance=1 | predicted: 'झटो' | ground truth: 'अटो'
  distance=1 | predicted: 'झटो' | ground truth: 'अटो'
  distance=1 | predicted: 'झटो' | ground truth: 'अटो'
  distance=1 | predicted: 'बनेपाशताला' | ground truth: 'बनेपाशाला'
  distance=1 | predicted: 'समाबजार' | ground truth: 'सभाबजार'
  distance=1 | predicted: 'सीतउद्योग' | ground truth: 'जीतउद्योग'
  distance=1 | predicted: 'नृत्यापोखरी' | ground truth: 'नृत्यपोखरी'
  distance=1 | predicted: 'सरकार' | ground truth: 'सरोकार'