# Phase 14: Medium model

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `10.929505`
- Best validation loss: `1.308225` at step `10000`
- Training reached the configured maximum of `10000` steps
- Best validation perplexity: `3.700`
- Best validation token accuracy: `73.58%`
- Held-out test loss: `1.279265`
- Held-out test perplexity: `3.594`
- Held-out test token accuracy: `73.90%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 5.822906 | 3.702030 | 37.46% | 3.00e-04 |
| 1000 | 3.284466 | 2.881175 | 47.10% | 2.98e-04 |
| 1500 | 2.732315 | 2.489249 | 53.19% | 2.93e-04 |
| 2000 | 2.415047 | 2.218373 | 57.37% | 2.84e-04 |
| 2500 | 2.224437 | 2.044471 | 60.17% | 2.72e-04 |
| 3000 | 1.998853 | 1.913105 | 62.43% | 2.56e-04 |
| 3500 | 1.845971 | 1.808313 | 64.32% | 2.39e-04 |
| 4000 | 1.752797 | 1.721298 | 65.74% | 2.19e-04 |
| 4500 | 1.678870 | 1.645932 | 67.06% | 1.98e-04 |
| 5000 | 1.603990 | 1.575003 | 68.40% | 1.76e-04 |
| 5500 | 1.564088 | 1.520185 | 69.33% | 1.54e-04 |
| 6000 | 1.404667 | 1.482254 | 70.26% | 1.32e-04 |
| 6500 | 1.331426 | 1.442031 | 71.00% | 1.11e-04 |
| 7000 | 1.299884 | 1.408255 | 71.59% | 9.12e-05 |
| 7500 | 1.264431 | 1.381448 | 71.97% | 7.36e-05 |
| 8000 | 1.265472 | 1.350578 | 72.50% | 5.85e-05 |
| 8500 | 1.197370 | 1.335422 | 73.02% | 4.63e-05 |
| 9000 | 1.109196 | 1.326214 | 73.19% | 3.73e-05 |
| 9500 | 1.097971 | 1.316159 | 73.45% | 3.18e-05 |
| 10000 | 1.095878 | 1.308225 | 73.58% | 3.00e-05 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle mich in meinem Vater Gegenwart. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Können Sie liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spielen Sie für mich. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Einer der große Kriegs ist eine Katze, wie man die Katze spielt. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte meine Haare schneiden Haare. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Verwirr nicht ihn an. <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb an diese Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tage konnten wenige Menschen im Ausland reisen. <eos>`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe mein Hotel abgesagt. <eos>`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine wahrliche Rede! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Erfolg des Sommerferien erzückte die Kinder. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantikanische Ozean entfernt Amerika von Europa.`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es wurde in jemanden, dass er geboren wurde.`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihr ein paar Schnee veracht. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Fährt diesen Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht der Hauptstadt. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde mir nie meine Meinung ändern. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe keine Sprachen gelernt. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es sagt Mädchen unter der Krebsführung „Das-Kost“. <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich würde dir gerne im Voraus für dich geben, dass Sie ihr das für Sie sich geben können. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, oder? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich habe seine Schriftzeit immer seiner Schriftstag auf der Schriftstag geführt.`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider verlässt das Essen, bevor der Winter vor dem Winter ausgegehört hat. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit verstanden? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Es war gestern, dass ich sie getroffen habe.`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einer Adresse auf Papier. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Mit seiner Mannes aus dem Riesen, weil er sie mit ihnen durch Klavier verhungern wurde, dass sie mit ihm aus dem Riesen ausgehen`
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
  "n_layer": 6,
  "n_head": 6,
  "n_embd": 384,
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
