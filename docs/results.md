# Results

Please find our publication at the following link: https://doi.org/mkfv.

If you use EDS-Pseudo, please cite us as below:

```
@article{eds_pseudo,
  title={Development and validation of a natural language processing algorithm to pseudonymize documents in the context of a clinical data warehouse},
  author={Tannier, Xavier and Wajsb{\"u}rt, Perceval and Calliger, Alice and Dura, Basile and Mouchet, Alexandre and Hilka, Martin and Bey, Romain},
  journal={Methods of Information in Medicine},
  year={2024},
  publisher={Georg Thieme Verlag KG}
}
```

Scores of the models of this version on AP-HP clinical notes, rerun at each version (commits and seeds in
[runs](#runs), commands in [reproducibility](reproducibility.md#results-page-experiments)).

Models:

- **RB**, the rules alone
- **ML**, the NER model alone, trained on 3,373 AP-HP documents, 3,207 AP-HP [form answers](#form-answers),
  5,213 synthetic answers generated from them and 9,233 synthetic notes generated from the public templates
- **Hybrid**, the ML model merged with the rules, which is the model we use at AP-HP
- **Public v2**, [eds-pseudo-public-v2](https://hf.co/AP-HP/eds-pseudo-public-v2), the same hybrid pipeline trained
  on synthetic notes only, which we publish
- **Public 0.4**, [eds-pseudo-public](https://hf.co/AP-HP/eds-pseudo-public) 0.4, the previous public model
- **Presidio**, the PII detector [Presidio](https://github.com/microsoft/presidio) 2.2.366 with the French
  `fr_core_news_lg` model of spaCy, as an outside baseline, scored on its own labels in
  [its section](#comparison-with-presidio)

Test set: 688 AP-HP documents, of which 340 notes appear twice, in their edspdf and their pdfbox text (see
[PDF extraction](#impact-of-the-pdf-extraction-step)), and 8 only in their pdfbox text.

Metrics, none of which count `HOPITAL` (annotated only to show the model what not to redact):

- **P / R / F1**: tokens with the right label
- **Redact**: identifying tokens detected whatever their label, i.e. that get redacted
- **Full redact**: documents whose identifying tokens all get redacted

## General results

Scores on the 688 test documents, mean over the 3 seeds of ML, Hybrid and Public v2.

--8<-- "docs/assets/figures/ml_vs_rb_table.html"

Same scores per label, with their spread over seeds. The menus choose the metric, the matching (`token`, or `entity`
where the bounds and the label must be right) and the test set (all, edspdf or pdfbox text of the 340 notes, or
[form answers](#form-answers)).

*If you have trouble seeing the chart, please refresh the page.*

```vegalite
{
  "schema-url": "../assets/figures/label_scores.json"
}
```

---

## Impact of the language model

Hybrid pipeline trained from CamemBERT AP-HP (CamemBERT further trained on AP-HP notes, our default), CamemBERT base
or DoctoBERT, on the 688 test documents.

--8<-- "docs/assets/figures/bert_ablation_table.html"

*If you have trouble seeing the chart, please refresh the page.*

```vegalite
{
  "schema-url": "../assets/figures/bert_ablation.json"
}
```

---

## Impact of the PDF extraction step

AP-HP notes are PDF files, turned into text by pdfbox with a fixed page mask, or by
[edspdf](https://github.com/aphp/edspdf) with a learned mask that drops most of the header, footer and margins:

- these parts hold most identifiers, so on the 340 notes extracted by both, the edspdf text keeps 3,329 of the 15,887
  identifiers of the pdfbox text (79% fewer, e.g. 77 phone numbers instead of 1,848)
- token scores barely change, but Full redact goes up with edspdf, since fewer identifiers are easier to all redact
  (71 of the 340 edspdf notes have none left)

--8<-- "docs/assets/figures/pdf_comparison_table.html"

---

## Impact of the number of training examples

How many annotated documents another hospital needs to train its own model:

- trained on 10 to 3,373 **private AP-HP documents**, without form answers, alone or with the 9,233 synthetic notes
- scored on the 688 test documents
- x axis in words (2,318 for 10 documents, 1,033,612 for all)
- mean over 3 seeds for 10 and 30 documents, one run above, and a flat line for the rules

*If you have trouble seeing the chart, please refresh the page.*

```vegalite
{
  "schema-url": "../assets/figures/limit_ablation.json"
}
```

## Impact of the missing note types

Pipeline trained without the notes of one type, against the pipeline trained on every type, on the test documents of
that type (103 prescriptions, 90 consultation reports, 102 imaging reports, 78 emergency reports).

*If you have trouble seeing the chart, please refresh the page.*

```vegalite
{
  "schema-url": "../assets/figures/doc_type_ablation.json"
}
```

---

## Form answers

Free-text answers of the emergency and maternity forms of AP-HP, which the models read after their question, e.g.
"Personne à prévenir : sa fille Marie Dupont 06 12 34 56 78":

- test set of 3,339 answers sampled to represent these forms (729 emergency, 2,610 maternity)
- **Unseen answers**: the 2,690 whose answer appears in no training or development example
- **Full redact**: answers whose identifying tokens all get redacted

--8<-- "docs/assets/figures/short_field_table.html"

Share of encounters and of persons whose answers all get redacted, estimated from the Full redact of each question and
the questions each encounter or person answered. Mean over seeds, with the 95% interval in brackets (1,000 resamples of
the fully redacted answers of each question).

--8<-- "docs/assets/figures/short_field_population_table.html"

## Comparison with Presidio

Our labels merged into the 5 labels of Presidio, on gold and predicted entities:

- `NOM`, `PRENOM` → `PERSON`
- `ADRESSE`, `VILLE`, `ZIP` → `LOCATION`
- `DATE`, `DATE_NAISSANCE` → `DATE_TIME`
- `MAIL` → `EMAIL_ADDRESS`, `TEL` → `PHONE_NUMBER`
- `IPP`, `NDA` and `SECU` have no Presidio label, so only the Redact of the [general results](#general-results) counts
  them

Token scores on the 688 test documents, mean over the 3 seeds of ML, Hybrid and Public v2.

--8<-- "docs/assets/figures/presidio_table.html"

## Runs

Experiment, eds-pseudo commit its runs started from, files changed on top of it, and seeds.

--8<-- "docs/assets/figures/runs_table.html"
