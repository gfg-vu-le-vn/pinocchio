# Phase 14: Large model

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `89914/4995/4996`
- Initial validation loss: `10.939942`
- Best validation loss: `1.227229` at step `10000`
- Training reached the configured maximum of `10000` steps
- Best validation perplexity: `3.412`
- Best validation token accuracy: `75.14%`
- Held-out test loss: `1.188978`
- Held-out test perplexity: `3.284`
- Held-out test token accuracy: `75.54%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 5.471961 | 3.564052 | 38.85% | 3.00e-04 |
| 1000 | 3.167178 | 2.763870 | 48.93% | 2.98e-04 |
| 1500 | 2.611749 | 2.374495 | 54.81% | 2.93e-04 |
| 2000 | 2.301997 | 2.125513 | 58.90% | 2.84e-04 |
| 2500 | 2.121535 | 1.950625 | 61.70% | 2.72e-04 |
| 3000 | 1.889220 | 1.824121 | 63.79% | 2.56e-04 |
| 3500 | 1.728929 | 1.723486 | 65.50% | 2.39e-04 |
| 4000 | 1.639727 | 1.637707 | 67.05% | 2.19e-04 |
| 4500 | 1.572658 | 1.564824 | 68.38% | 1.98e-04 |
| 5000 | 1.493620 | 1.492426 | 69.73% | 1.76e-04 |
| 5500 | 1.456477 | 1.433779 | 70.75% | 1.54e-04 |
| 6000 | 1.274536 | 1.401345 | 71.64% | 1.32e-04 |
| 6500 | 1.193895 | 1.363370 | 72.25% | 1.11e-04 |
| 7000 | 1.164556 | 1.329251 | 72.94% | 9.12e-05 |
| 7500 | 1.130306 | 1.295351 | 73.53% | 7.36e-05 |
| 8000 | 1.130626 | 1.268656 | 74.09% | 5.85e-05 |
| 8500 | 1.056477 | 1.254158 | 74.51% | 4.63e-05 |
| 9000 | 0.945471 | 1.246451 | 74.78% | 3.73e-05 |
| 9500 | 0.934975 | 1.235827 | 74.96% | 3.18e-05 |
| 10000 | 0.932185 | 1.227229 | 75.14% | 3.00e-05 |

## Fixed held-out samples

- EN: I feel uneasy in my father's presence.
  - Reference: `Ich fühle mich in der Gegenwart meines Vaters unwohl. <eos>`
  - Generated: `Ich fühle unglich für mein Vateres Gegenwart. <eos>`
- EN: Can you deliver that?
  - Reference: `Kannst du das überbringen? <eos>`
  - Generated: `Kannst du das liefern? <eos>`
- EN: Play Chopin for me.
  - Reference: `Spiel mir Chopin. <eos>`
  - Generated: `Spiel mir Chopin. <eos>`
- EN: One of the great mysteries of life is how a cat decides what to do next.
  - Reference: `Eines der größten Mysterien des Lebens ist, wie eine Katze entscheidet, was als Nächstes zu tun ist. <eos>`
  - Generated: `Eines großen Lebens der nächste sind, was man eine Katze zu tun ist, was man nächste Menschen vertrau. <eos>`
- EN: I had my hair cut at the barber's.
  - Reference: `Ich habe mir beim Barbier die Haare schneiden lassen. <eos>`
  - Generated: `Ich hatte mir die Haare in der Friseur beim Friseur. <eos>`
- EN: Don't accuse him of that.
  - Reference: `Wirf ihm das nicht vor. <eos>`
  - Generated: `Überzeugen Sie ihn nicht durch. <eos>`
- EN: He died of that disease.
  - Reference: `Er ist an dieser Krankheit gestorben. <eos>`
  - Generated: `Er starb an dieser Krankheit. <eos>`
- EN: In those days, few people could travel abroad.
  - Reference: `Damals konnten nur wenige Leute ins Ausland reisen. <eos>`
  - Generated: `In dieser Tagen könnten die Menschen nach sein, das im Ausland reisen.`
- EN: I canceled my hotel reservation.
  - Reference: `Ich stornierte meine Hotelreservation. <eos>`
  - Generated: `Ich habe meine Reservierung auf dem Hotel abgesagt.`
- EN: She is a true witch!
  - Reference: `Sie ist wirklich eine Hexe! <eos>`
  - Generated: `Sie ist eine interessiert! <eos>`
- EN: I come from England.
  - Reference: `Ich bin aus England. <eos>`
  - Generated: `Ich komme aus England. <eos>`
- EN: The extension of the summer vacation delighted the children.
  - Reference: `Da die Sommerferien verlängert wurden, freuten sich die Kinder. <eos>`
  - Generated: `Die Erfolg der Sommerferien der Sommerferien. <eos>`
- EN: The Atlantic Ocean separates America from Europe.
  - Reference: `Der Atlantik trennt Amerika von Europa. <eos>`
  - Generated: `Der Atlantische Ozean lief von Europa. <eos>`
- EN: It was in 1950 that he was born.
  - Reference: `Es war 1950, als er geboren wurde. <eos>`
  - Generated: `Es wurde in jener Zeit geboren, dass er geboren wurd`
- EN: He bought her some chocolates.
  - Reference: `Er hat ihr Pralinen gekauft. <eos>`
  - Generated: `Er hat ihr ein paar Pokrat gekauft. <eos>`
- EN: Does this bus go to the museum?
  - Reference: `Fährt dieser Bus zum Museum? <eos>`
  - Generated: `Fährt diesen Bus zum Museum? <eos>`
- EN: This is not witchcraft.
  - Reference: `Das ist keine Hexerei. <eos>`
  - Generated: `Das ist nicht bei der Diskussion. <eos>`
- EN: I will never change my mind.
  - Reference: `Ich werde meine Meinung nie ändern. <eos>`
  - Generated: `Ich werde mich nie meine Meinung ändern. <eos>`
- EN: I didn't study either of the languages.
  - Reference: `Ich lernte keine von diesen Sprachen. <eos>`
  - Generated: `Ich habe nicht aus der Sprachen gelernt. <eos>`
- EN: It says girls born under Cancer are 'daring'.
  - Reference: `Man sagt, dass Mädchen, die unter dem Zeichen Krebs geboren wurden, kühn sind. <eos>`
  - Generated: `Es ist unter unter unter unter unter unter unter unterhielbarem Sprache. <eos>`
- EN: I would like to thank you in advance for any help that you are able to give her.
  - Reference: `Ich möchte dir im Voraus für jedwede Hilfe danken, die du ihr zu geben vermagst. <eos>`
  - Generated: `Ich würde dir gern danken, dass du ihn um jeden danken König geben könnte. <eos>`
- EN: You can swim, can't you?
  - Reference: `Du kannst doch schwimmen, oder? <eos>`
  - Generated: `Du kannst schwimmen, nicht wahr? <eos>`
- EN: I scribbled down his address in the back of my diary.
  - Reference: `Ich kritzelte seine Adresse auf die Rückseite meines Tagebuchs. <eos>`
  - Generated: `Ich schätze seine Adresse im Adresse seiner Tagebuch. <eos>`
- EN: I bought a new bag.
  - Reference: `Ich kaufte eine neue Tasche. <eos>`
  - Generated: `Ich habe eine neue Tasche gekauft. <eos>`
- EN: Unfortunately, the food supplies gave out before the end of winter.
  - Reference: `Leider gingen die Nahrungsmittelvorräte vor Ende des Winters zu Ende. <eos>`
  - Generated: `Leider hat das Essensgeben, bevor der Winter vor dem Ende des Winter ausgegeben hat. <eos>`
- EN: Why did he quit his job?
  - Reference: `Warum hat er diese Stelle aufgegeben? <eos>`
  - Generated: `Warum hat er seine Arbeit gekündigt? <eos>`
- EN: It was yesterday that I met her.
  - Reference: `Ich habe sie gestern getroffen. <eos>`
  - Generated: `Gestern habe ich sie getroffen. <eos>`
- EN: I wrote down his address on a piece of paper.
  - Reference: `Ich schrieb seine Adresse auf ein Stück Papier. <eos>`
  - Generated: `Ich schrieb seine Adresse auf einer Adresse. <eos>`
- EN: With his crew stranded at sea, Christopher Columbus was able to save them from starvation by pulling 100 rabbits out of his hat.
  - Reference: `Als seine Crew strandete, konnte Christoph Columbus sie vor dem Hungertod retten, indem er 100 Kaninchen aus seinem Hut zauberte. <eos>`
  - Generated: `Bei seiner Trauer auf dem Landeilte es, von ihnen zu sparen, konnte man von seinem Kaninchen aus dem Menge auszugehen. <eos>`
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
