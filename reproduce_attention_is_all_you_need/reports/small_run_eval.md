# Phase 10: Small real run

Leading word: generalization.

- Result: COMPLETE
- Device: `cuda`
- Split: `9000/500/500`
- Initial validation loss: `10.908735`
- Best validation loss: `1.613378` at step `3000`
- Best validation perplexity: `5.020`
- Best validation token accuracy: `69.58%`
- Held-out test loss: `1.722482`
- Held-out test perplexity: `5.598`
- Held-out test token accuracy: `68.12%`

## Learning curve

| Step | Interval train loss | Validation loss | Validation token accuracy |
| ---: | ---: | ---: | ---: |
| 500 | 3.815981 | 2.537374 | 53.51% |
| 1000 | 2.260491 | 2.041473 | 61.46% |
| 1500 | 1.795529 | 1.793343 | 65.77% |
| 2000 | 1.486599 | 1.689774 | 67.60% |
| 2500 | 1.250754 | 1.617961 | 68.94% |
| 3000 | 1.057612 | 1.613378 | 69.58% |
| 3500 | 0.916424 | 1.619279 | 69.77% |
| 4000 | 0.798050 | 1.633251 | 70.22% |
| 4500 | 0.699633 | 1.645455 | 70.30% |
| 5000 | 0.597713 | 1.670916 | 70.71% |
| 5500 | 0.529502 | 1.736708 | 70.49% |
| 6000 | 0.471699 | 1.761100 | 70.47% |
| 6500 | 0.419349 | 1.786452 | 70.54% |
| 7000 | 0.375003 | 1.803260 | 70.62% |
| 7500 | 0.335097 | 1.847513 | 70.31% |
| 8000 | 0.306451 | 1.881901 | 70.63% |
| 8500 | 0.281834 | 1.905663 | 70.43% |
| 9000 | 0.264844 | 1.913351 | 70.59% |
| 9500 | 0.243509 | 1.951724 | 70.58% |
| 10000 | 0.228019 | 1.964270 | 70.64% |

## Fixed held-out samples

- EN: A woman wearing a veil is sitting in front of a blanket.
  - Reference: `Eine Frau mit einem Schleier sitzt vor einer Decke. <eos>`
  - Generated: `Eine Frau mit einer beleucht vor einem Telefon. <eos>`
- EN: A male in a black shirt, and black pants, working on the engine of an old, green antique automobile, with a yellow gas canister sitting on the grass.
  - Reference: `Ein Mann in einem schwarzen Hemd und schwarzen Hosen, der auf dem Motor eines alten, grünen, antiken Autos arbeitet, während ein gelber Benzinkanister im Gras steht. <eos>`
  - Generated: `Eine männliche Person in einem schwarzen Hemden, die an einem alten Wiesigen Gegel und einem alten Wettenschwand arbeitet, mit einer Wiese. <eos>`
- EN: An older man with a "slow" sign smiles at the camera.
  - Reference: `Ein älterer Mann mit einem „slow“-Schild lächelt in die Kamera. <eos>`
  - Generated: `Ein älterer Mann mit einem „Obama“-Kolken in der Kamera lächelt. <eos>`
- EN: A smiling young woman in an orange jacket and jeans, walking down a hiking trail.
  - Reference: `Eine lächelnde junge Frau in orangefarbener Jacke und Jeans geht einen Wanderweg entlang. <eos>`
  - Generated: `Eine lächelnde Frau in orangefarbener Jacke und Jeans geht auf einen orangefarbenen Pfad entlang. <eos>`
- EN: A group of people walking down a trail in the woods.
  - Reference: `Eine Gruppe geht einen Pfad im Wald hinunter. <eos>`
  - Generated: `Eine Gruppe geht in einem Weg in der Luft über den Wald. <eos>`
- EN: Two young girls, one blond and the other brunette, jump on a green couch in a bright, sun drenched room.
  - Reference: `Zwei kleine Mädchen, eins blond und eins brünett, springen auf einer grünen Couch in einem hellen, sonnendurchfluteten Zimmer. <eos>`
  - Generated: `Zwei kleine Männer, ein grünen Jungen, und ein grünen Couch auf einem grünen Sofa spielen. <eos>`
- EN: An old man with a mustache is sitting down holding a gun and smiling.
  - Reference: `Ein sitzender alter Mann mit Schnauzbart hält ein Gewehr und lächelt. <eos>`
  - Generated: `Ein alter Mann mit Schnurrbart sitzt mit einer Schusswaffe und lächelt eine Schusswaffe. <eos>`
- EN: A young man playing an electric guitar while sitting on the sidewalk.
  - Reference: `Ein junger Mann sitzt auf dem Gehsteig und spielt E-Gitarre. <eos>`
  - Generated: `Ein junger Mann spielt auf dem Bürgersteig und spielt auf dem Bürgersteig.`
- EN: A man wearing glasses and a blue jacket is smiling while men behind him are cooking on a grill.
  - Reference: `Ein Mann mit Brille und blauer Jacke lächelt, während Männer hinter ihm auf einem Grill kochen. <eos>`
  - Generated: `Ein Mann mit Brille und lächelt ein lächelt, während ein Mädchen zusieht. <eos>`
- EN: A little girl sits in a highchair, looking unhappy.
  - Reference: `Ein kleines Mädchen sitzt in einem Hochstuhl und schaut unglücklich drein. <eos>`
  - Generated: `Ein kleines Mädchen sitzt in einem Hochstuhl und schaut aus. <eos>`
- EN: There is a construction site with a backhoe and a man with a shovel.
  - Reference: `Eine Baustelle mit einem Bagger und einem Mann mit einer Schaufel ist zu sehen. <eos>`
  - Generated: `Eine Baustelle steht mit einem Bauen und ein Mann auf ein Mann mit einem Mann und einer Schaufel.`
- EN: An Asian man lies on a tiled floor with two children, using old clothes for pillows.
  - Reference: `Ein asiatischer Mann liegt mit zwei Kindern auf einem Fliesenboden und verwendet alte Kleidung als Kissen. <eos>`
  - Generated: `Ein asiatischer Mann liegt auf einem gekleidetenenen und zwei Kinder, die auf einem alten Lieder. <eos>`
- EN: A woman with short blond-hair rises from a chair as another woman in a burgundy shirt laughs.
  - Reference: `Eine Frau mit kurzen blonden Haaren steht von einem Stuhl auf, während eine andere Frau in einem burgunderroten Oberteil lacht. <eos>`
  - Generated: `Eine Frau mit kurzem Haar, die einen anderen Frau mit einem anderen Frau mit kurzen Bikini schaut. <eos>`
- EN: A group of people are eating in a restaurant with a mural of a lady shopping behind them.
  - Reference: `Eine Gruppe von Menschen isst in einem Restaurant, hinter ihnen ist ein Wandbild von einer Dame beim Einkaufen. <eos>`
  - Generated: `Eine Gruppe, die ein Einkaufenster mit einem Restaurant vor einem Einkaufswagen. <eos>`
- EN: A person on a motorcycle popping a wheelie in a parkinglot.
  - Reference: `Ein Mensch auf einem Motorrad fährt auf einem Parkplatz nur auf dem Hinterrad. <eos>`
  - Generated: `Eine Person auf einem Motorrad lächelndlicher von einem Parkplatz einen Parkplatz. <eos>`
- EN: A child is jumping into the water next to a pile of seaweed.
  - Reference: `Ein Kind springt neben einem Haufen Seetang ins Wasser. <eos>`
  - Generated: `Ein Kind springt neben einem Haufen ins Wasser. <eos>`
- EN: People skate in an urban outdoor ice skating rink
  - Reference: `Menschen fahren Schlittschuh auf einer Outdoor-Eislaufbahn in einer Stadt. <eos>`
  - Generated: `Leute in einer städtischen Umgebung auf einer städtischen Wettbahn. <eos>`
- EN: A man demonstrating how a computer system works.
  - Reference: `Ein Mann zeigt, wie ein Computersystem funktioniert. <eos>`
  - Generated: `Ein Mann kommt bei einem Computerbildschirm. <eos>`
- EN: Two old men with hats are standing in between cars with their accordions.
  - Reference: `Zwei alte Männer mit Hüten stehen mit Akkordeons zwischen Autos. <eos>`
  - Generated: `Zwei alte Männer mit Hüten und mehreren zwischen Baum mit ihre anderen. <eos>`
- EN: A brindle-coated dog is growling at a jumping brown dog with purple collar inside a park enclosure.
  - Reference: `In einem Park knurrt ein gestromerter Hund einen springenden braunen Hund mit violettem Halsband an. <eos>`
  - Generated: `Ein gefroamerikanischer Hund mit einem braunen Hund, der in einem braunen Hund mit einem großen Hund mit einem roten`
- EN: Two men fighting while playing frisbee.
  - Reference: `Zwei Männer, die Frisbee spielen und miteinander kämpfen. <eos>`
  - Generated: `Zwei Männer kämpfen spielen, während eine Frisbee. <eos>`
- EN: A man in a black outfit poses in front of the eiffel tower.
  - Reference: `Ein Mann mit schwarzem Outfit posiert vor dem Eiffelturm. <eos>`
  - Generated: `Ein Mann in schwarzem Outfit posiert vor dem anderen Mann. <eos>`
- EN: Two men beating on drums and one man blowing a horn sitting outside.
  - Reference: `Zwei Männer schlagen Trommeln und ein Mann bläst ein Horn; sie sitzen im Freien. <eos>`
  - Generated: `Zwei Männer sitzen und ein Mann, ein Mann sitzen draußen im Freien und einander. <eos>`
- EN: A little girl is sitting in the grass balancing a rock on her arm.
  - Reference: `Ein kleines Mädchen sitzt im Gras und balanciert einen Stein auf dem Arm. <eos>`
  - Generated: `Ein kleines Mädchen sitzt auf dem Gras und fährt einen Felsen. <eos>`
- EN: A girl with a pink striped shirt is walking up a set of stone stairs.
  - Reference: `Ein Mädchen mit einem rosafarbenen gestreiften Hemd geht eine Steintreppe hinauf. <eos>`
  - Generated: `Ein Mädchen mit einem pinkfarbenen Hemd geht eine Treppe hoch. <eos>`
- EN: A female is working in a laboratory with science equipment.
  - Reference: `Eine weibliche Person arbeitet in einem Labor mit Forschungsausrüstung. <eos>`
  - Generated: `Eine weibliche Person arbeitet mit einem Labor. <eos>`
- EN: A blond lady in a pink shirt is singing in front of a brick wall.
  - Reference: `Eine blonde Dame in pinkfarbenem Hemd singt vor einer Ziegelmauer. <eos>`
  - Generated: `Eine blonde Dame in pinkfarbenem Hemd singt vor einer Ziegelmauer. <eos>`
- EN: Child in orange jacket and a helmet playing in the snow.
  - Reference: `Ein Kind mit einer orangefarbenen Jacke und einem Helm spielt im Schnee. <eos>`
  - Generated: `Kind in orangefarbener Jacke und Helm spielt im Schnee. <eos>`
- EN: Urban Tree worker pruning a tree while suspended by a harness.
  - Reference: `Städtische Baumarbeiter sind in Geschirren aufgehängt und stutzen einen Baum. <eos>`
  - Generated: `Ein Arbeiter, der einen Baumverkommt, während eine verwirrachsstet, während ein`
- EN: A man dressed as a cook enjoys a meal and bottle of wine in an empty restaurant.
  - Reference: `Ein als Koch gekleideter Mann in einem leeren Restaurant genießt eine Mahlzeit und eine Flasche Wein. <eos>`
  - Generated: `Ein Mann und Küche sich an einem leeren Gegelkommenstand und bereitet ein Essen. <eos>`

## Configuration

```json
{
  "num_examples": 10000,
  "train_fraction": 0.9,
  "valid_fraction": 0.05,
  "block_size": 128,
  "n_layer": 4,
  "n_head": 4,
  "n_embd": 256,
  "dropout": 0.1,
  "batch_size": 32,
  "eval_batch_size": 32,
  "learning_rate": 0.0003,
  "weight_decay": 0.1,
  "max_steps": 10000,
  "eval_interval": 500,
  "gradient_clip": 1.0,
  "sample_count": 30,
  "seed": 7
}
```
