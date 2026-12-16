# Phase 14: Elarge model

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `10.967086`
- Best validation loss: `1.174473` at step `10000`
- Training reached the configured maximum of `10000` steps
- Best validation perplexity: `3.236`
- Best validation token accuracy: `76.07%`
- Held-out test loss: `1.130389`
- Held-out test perplexity: `3.097`
- Held-out test token accuracy: `76.48%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 4.831547 | 3.295871 | 41.23% | 3.00e-04 |
| 1000 | 2.920864 | 2.554763 | 51.53% | 2.98e-04 |
| 1500 | 2.400113 | 2.211512 | 56.88% | 2.93e-04 |
| 2000 | 2.124832 | 1.987010 | 60.62% | 2.84e-04 |
| 2500 | 1.974615 | 1.847289 | 62.93% | 2.72e-04 |
| 3000 | 1.748084 | 1.736842 | 65.00% | 2.56e-04 |
| 3500 | 1.585659 | 1.662713 | 66.24% | 2.39e-04 |
| 4000 | 1.512910 | 1.580375 | 67.76% | 2.19e-04 |
| 4500 | 1.457063 | 1.507844 | 69.01% | 1.98e-04 |
| 5000 | 1.381790 | 1.437862 | 70.49% | 1.76e-04 |
| 5500 | 1.348171 | 1.384601 | 71.33% | 1.54e-04 |
| 6000 | 1.131390 | 1.357288 | 72.26% | 1.32e-04 |
| 6500 | 1.047401 | 1.314155 | 73.04% | 1.11e-04 |
| 7000 | 1.016640 | 1.274269 | 73.66% | 9.12e-05 |
| 7500 | 0.980352 | 1.241116 | 74.42% | 7.36e-05 |
| 8000 | 0.976702 | 1.211779 | 74.88% | 5.85e-05 |
| 8500 | 0.902294 | 1.198205 | 75.41% | 4.63e-05 |
| 9000 | 0.741123 | 1.188145 | 75.72% | 3.73e-05 |
| 9500 | 0.733150 | 1.182733 | 75.90% | 3.18e-05 |
| 10000 | 0.731617 | 1.174473 | 76.07% | 3.00e-05 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle mich in meinem Vater Gegenwart. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Kannst du das liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spiel riss mich an. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Einer der große Kriminalität ist, wie man eine Katze aus dem, was man ihm geschafft hat. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte mir die Haare, die Haare schneiden lassen. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Überwirr ihn nicht der Gegenwart! <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb an dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tage könnte das Leute reisen, um ins Ausland zu reisen.`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe meine Reservierung abgesagt. <eos>`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine wahre Hexe! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Erde der Sommerferien der Sommerferien beschuldigt die Kinder. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantische Ozean konnte Amerika nach Europa.`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es war in diesem 1950. <eos>`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihre Schokolade gekauft. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Fährt dieser Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist keine Hexe. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde mich nie entscheiden. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe keine der Sprachen studiert. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es sagt, dass unter unserer Krebsfrauen sind "Sie "Aberhaupt. <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich würde Ihnen im Voraus geben, dass Sie das für ihre Hilfe geben können. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, oder? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich habe die Mutter vor meiner Adresse auf dem Tagebuchbuch nachgelassen. <eos>`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider, das Essen vor dem Ende der Zeit ausgegeben hat, bevor der Winter war. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit aufgegeben? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Es war gestern, dass ich sie getroffen habe.`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einer komme. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Bei seiner Meeitsgebietungen zu sparen, wie vor dem Sehalt von ihnen aus dem Seinem Einhalt von Kolumbus konnte. <eos>`
- EN: He loves singing.
  - Reference: `Er liebt es zu singen. <eos>`
  - Generated: `Er singt gerne. <eos>`

## Configuration

```json
{
  "num_examples": 99905,
  "train_fraction": 0.9,
  "valid_fraction": 0.05,
  "block_size": 128,
  "n_layer": 8,
  "n_head": 16,
  "n_embd": 1024,
  "dropout": 0.1,
  "batch_size": 32,
  "eval_batch_size": 32,
  "learning_rate": 0.0003,
  "warmup_steps": 500,
  "min_learning_rate_ratio": 0.1,
  "weight_decay": 0.1,
  "max_steps": 10000,
  "eval_interval": 500,
  "early_stopping_patience": 4,
  "gradient_clip": 1.0,
  "sample_count": 30,
  "seed": 7
}
```
