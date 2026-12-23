# Receipt Reader | OCR & Machine Learning

[![Tests](https://github.com/HilSavaliya/receipt-reader/actions/workflows/tests.yml/badge.svg)](https://github.com/HilSavaliya/receipt-reader/actions/workflows/tests.yml)

> **Portfolio learning project:** developed with AI assistance. [Verified synthetic photo example](#verified-synthetic-example) · [Reproducible training](#current-reproducible-training).

**Verified evaluation:** 93.4% total-selection accuracy on 625 supplied receipt text-box files (five folds split by receipt), versus 66.6% for the keyword rule. This is a clean-text result, not photo OCR accuracy; the historical photo and date benchmarks below were not rerun.

Takes a photo of a printed receipt and pulls out the **date** and the **total**,
then writes them to a CSV you can open in Excel. Everything runs on your own machine:
the OCR is [RapidOCR](https://github.com/RapidAI/RapidOCR), so there's no API key and nothing is uploaded.

Finding the total sounds easy until you look at real receipts. They print subtotal, tax,
rounding, cash paid and change, often in the same font, and the biggest number is usually
the cash handed over, not the total.

## Historical results

Original project documentation reported results on 626 labelled receipts from the ICDAR 2019 SROIE dataset, 5-fold cross-validation
(split by receipt, so the model never sees a receipt it's tested on):

| How the total is picked | On the dataset's own text | On OCR of the photos |
|---|---|---|
| Biggest amount on the receipt | 47.3% | 45.8% |
| Amount on the last row saying "TOTAL" | 66.6% | 61.2% |
| **Trained model** | **92.7%** | **86.4%** |

Historical date results: 99.0% on the dataset's text, 93.6% on OCR. The date rules were developed using
these same receipts, so treat the date numbers as optimistic.

## How the total is found

1. Every amount with two decimals becomes a candidate.
2. Each candidate gets 33 numbers describing it: how big it is compared with the others,
   how many times it's printed, where it sits on the page, and which words are on its row
   (TOTAL, SUB TOTAL, CASH, CHANGE, GST, ROUNDING...).
3. A gradient boosting classifier scores every candidate. The highest score is the answer.

## Experimental findings

- **The total is the number printed most often.** It shows up next to TOTAL, again next to
  CASH or CARD, and sometimes in the tax summary. "How many times is this printed" turned out
  to be the most useful feature, followed by how big the number is compared with the others.
  The TOTAL keyword itself mattered less than the simple keyword rules suggest.
- **The last row that says TOTAL is often not the total.** Many receipts end with a tax
  summary: "GST @6% INCLUDED IN TOTAL", "TAX TOTAL", "TOTAL SAVINGS", "TOTAL EXCLUDED TAX".
  That's why the keyword rule tops out at 66.6%.
- **OCR mistakes set a ceiling.** On 30 receipts (4.8%) the OCR never reads the correct total
  at all, so no model on top of it can get them. Most of the drop from 92.7% to 86.4% is OCR,
  not the model.
- **Some "mistakes" are rounding.** Malaysian receipts round to 5 sen, so the label says 8.50
  while the receipt also prints 8.48. The model sometimes picks the unrounded one.
- **Dates break in boring ways.** OCR glues the time onto the year ("25/12/20188:13"), and
  product codes like "WA03 - 24/240" look like dates. Requiring both separators to match
  fixed most of the false matches.

The original notes also describe an OCR-trained variant with 87.1% photo accuracy.
These historical OCR and date results were not rerun during the training repair.

## Current reproducible training

The training module was added to make the documented fresh-install workflow functional.
A new run on the corrected public SROIE text-box dataset used 625 receipts (one blank
total label excluded), with five folds split by receipt.

| Method | Accuracy on supplied text boxes |
|---|---:|
| Largest amount | 47.4% |
| Last TOTAL rule | 66.6% |
| Gradient boosting total selector | 93.4% |

The current trainer fits only labelled text boxes, optionally evaluates locally cached
OCR on the same held-out receipts, and saves a final model. No OCR photos were evaluated
in the run above; the historical 86.4% photo result remains separate.
The dataset and model artifacts are not included in this repository. Obtain the research
dataset separately and use it in accordance with its applicable terms. Keep actual receipts
in an ignored local `private/` directory rather than committing them. Load only models you
trained or otherwise trust; joblib artifacts can execute code when loaded.

## Run it

```bash
pip install -r requirements.txt

# training data: the corrected SROIE copy from github.com/zzzDavid/ICDAR-2019-SROIE
git clone --depth 1 https://github.com/zzzDavid/ICDAR-2019-SROIE.git sroie
python -m src.cache_ocr --data sroie/data   # optional, ~10 min: OCR every photo for the photo scores
python -m src.train --data sroie/data       # evaluates and saves the model

python read_receipts.py private/photos/ receipts.csv   # your own photos -> CSV
python app.py                                     # upload a photo in the browser
pip install pytest                                # optional test dependency
python -m pytest                                  # includes synthetic model training tests
```

## Verified synthetic example

A generated test receipt with a total of 27.00, cash tendered of 50.00 and no real
merchant or personal details was processed with RapidOCR and the newly trained model.
The actual prediction was:

```text
Date: 2018-12-25
Total: 27.00
```

This is one local smoke test, not a photo-dataset accuracy measurement.

## Files

- `src/receipt.py`: reads OCR output into lines with their position
- `src/total.py`: candidates, features and the two baseline rules
- `src/date.py`: date patterns and validation
- `src/ocr.py`: photo to lines with RapidOCR
- `src/train.py`: cross-validation and the final model
- `read_receipts.py`, `app.py`: the CSV tool and the web demo

## Limitations

- The original dataset contains 626 receipts from Malaysian shops, mostly from 2017 and 2018 (625 usable total labels in the current evaluation). Indian GST bills
  look different (CGST and SGST lines, ₹, amounts without decimals), so expect it to need
  retraining on local receipts before it works well here.
- Amounts must have two decimals. "Total 450" won't be found.
- It reads date and total only. Shop name and line items are next.
