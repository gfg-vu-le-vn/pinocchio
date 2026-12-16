# Phase 14: Large model (50k continuation)

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `1.227229`
- Best validation loss: `1.170715` at step `29000`
- Early stopping at step `33000` after `4` non-improving evaluations
- Best validation perplexity: `3.224`
- Best validation token accuracy: `77.07%`
- Held-out test loss: `1.127306`
- Held-out test perplexity: `3.087`
- Held-out test token accuracy: `77.46%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 11000 | 0.902386 | 1.226151 | 75.28% | 2.69e-05 |
| 12000 | 0.854882 | 1.219464 | 75.51% | 2.63e-05 |
| 13000 | 0.814527 | 1.219016 | 75.57% | 2.57e-05 |
| 14000 | 0.760704 | 1.217667 | 75.66% | 2.51e-05 |
| 15000 | 0.726727 | 1.213362 | 75.89% | 2.44e-05 |
| 16000 | 0.694012 | 1.222235 | 75.94% | 2.37e-05 |
| 17000 | 0.657840 | 1.220439 | 75.95% | 2.30e-05 |
| 18000 | 0.703822 | 1.210964 | 76.12% | 2.22e-05 |
| 19000 | 0.679900 | 1.216975 | 76.20% | 2.15e-05 |
| 20000 | 0.674220 | 1.210287 | 76.34% | 2.07e-05 |
| 21000 | 0.780459 | 1.189988 | 76.46% | 1.99e-05 |
| 22000 | 0.726245 | 1.188398 | 76.56% | 1.90e-05 |
| 23000 | 0.714818 | 1.186065 | 76.63% | 1.82e-05 |
| 24000 | 0.718473 | 1.179814 | 76.73% | 1.73e-05 |
| 25000 | 0.676606 | 1.182908 | 76.77% | 1.65e-05 |
| 26000 | 0.683430 | 1.177301 | 76.91% | 1.57e-05 |
| 27000 | 0.678595 | 1.175536 | 76.99% | 1.48e-05 |
| 28000 | 0.641383 | 1.176117 | 77.03% | 1.40e-05 |
| 29000 | 0.658435 | 1.170715 | 77.07% | 1.31e-05 |
| 30000 | 0.645794 | 1.172786 | 77.12% | 1.23e-05 |
| 31000 | 0.626645 | 1.174972 | 77.12% | 1.15e-05 |
| 32000 | 0.623041 | 1.171832 | 77.23% | 1.08e-05 |
| 33000 | 0.614655 | 1.171026 | 77.25% | 1.00e-05 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich führe ungliche Gegenwart meines Vaters. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Kannst du das liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spielen Sie an mir. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Eines großen Kriminalromas ist ein großes Leben, was sich um neuehen zu tun. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte mir die Haare am Friseur beim Friseur. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Überzeugen Sie ihn nicht darum. <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb an dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tagen könnte man das Leute ins Ausland reisen. <eos>`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe meine Reservierung auf dem Hotel gestiegen.`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine Hexe! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Erfolg der Sommerferien der Sommerferien sückte. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantische Ozean trennt Amerika von Europa. <eos>`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es wurde in Bob geboren, dass er geboren wurde.`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihr Pralin gekauft. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Fährt dieser Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht bewusst. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde mich nie meine Meinung ändern. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe kein der Sprachen mehr gelernt. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es heißt geboren, unter unter Krebsfällen sich "Abericher" sind". <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich möchte dir gern danke für jeden Fall helfen, dass du ihr dankst. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, nicht wahr? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich habe zurückgezogen seine Adresse in meine Tagebuch zurückgezogen.`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider hat das Essen deswegs ausgegeben, bevor es bis zum Ende war. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit gekündigt? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Gestern traf ich sie. <eos>`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Mit seiner Gefahrkette angefangen, sah aber vom Sehen vor dem Rückenschaften von Nagel auszugehen, indem sie sie sich schon`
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
  "n_head": 8,
  "n_embd": 512,
  "dropout": 0.1,
  "batch_size": 32,
  "eval_batch_size": 32,
  "learning_rate": 3e-05,
  "warmup_steps": 0,
  "min_learning_rate_ratio": 0.1,
  "weight_decay": 0.1,
  "max_steps": 50000,
  "eval_interval": 1000,
  "early_stopping_patience": 4,
  "gradient_clip": 1.0,
  "sample_count": 30,
  "seed": 7
}
```
