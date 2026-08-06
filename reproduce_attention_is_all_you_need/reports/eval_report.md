# Phase 11: Evaluation harness

Leading word: measurement.

- Checkpoint: `reproduce_attention_is_all_you_need/checkpoints/checkpoint_small_run.pt`
- Fixed held-out examples: `30`
- Mechanically clean outputs: `27/30`

## Automatic checks

| Check | Passed | Rate |
| --- | ---: | ---: |
| non_empty | 30/30 | 100.00% |
| stops_with_eos | 30/30 | 100.00% |
| no_special_token_leakage | 30/30 | 100.00% |
| not_source_copy | 30/30 | 100.00% |
| german_signal | 30/30 | 100.00% |
| length_sane | 30/30 | 100.00% |
| no_repetition | 27/30 | 90.00% |

`german_signal` is a lexical heuristic, not a language classifier or a quality score.

## Human error categories

| Category | Count |
| --- | ---: |
| EMPTY | 0 |
| GOOD | 2 |
| GRAMMAR_BAD | 8 |
| MEANING_WRONG | 8 |
| PARTIAL | 9 |
| REPEATED | 3 |
| SOURCE_COPY | 0 |
| SPECIAL_TOKEN_LEAK | 0 |
| WRONG_LANGUAGE | 0 |

## Records

### 1. MEANING_WRONG

- EN: A woman wearing a veil is sitting in front of a blanket.
- Reference: `Eine Frau mit einem Schleier sitzt vor einer Decke. <eos>`
- Output: `Eine Frau mit einer beleucht vor einem Telefon. <eos>`
- Failed checks: `none`

### 2. GRAMMAR_BAD

- EN: A male in a black shirt, and black pants, working on the engine of an old, green antique automobile, with a yellow gas canister sitting on the grass.
- Reference: `Ein Mann in einem schwarzen Hemd und schwarzen Hosen, der auf dem Motor eines alten, grünen, antiken Autos arbeitet, während ein gelber Benzinkanister im Gras steht. <eos>`
- Output: `Eine männliche Person in einem schwarzen Hemden, die an einem alten Wiesigen Gegel und einem alten Wettenschwand arbeitet, mit einer Wiese. <eos>`
- Failed checks: `none`

### 3. MEANING_WRONG

- EN: An older man with a "slow" sign smiles at the camera.
- Reference: `Ein älterer Mann mit einem „slow“-Schild lächelt in die Kamera. <eos>`
- Output: `Ein älterer Mann mit einem „Obama“-Kolken in der Kamera lächelt. <eos>`
- Failed checks: `none`

### 4. PARTIAL

- EN: A smiling young woman in an orange jacket and jeans, walking down a hiking trail.
- Reference: `Eine lächelnde junge Frau in orangefarbener Jacke und Jeans geht einen Wanderweg entlang. <eos>`
- Output: `Eine lächelnde Frau in orangefarbener Jacke und Jeans geht auf einen orangefarbenen Pfad entlang. <eos>`
- Failed checks: `none`

### 5. MEANING_WRONG

- EN: A group of people walking down a trail in the woods.
- Reference: `Eine Gruppe geht einen Pfad im Wald hinunter. <eos>`
- Output: `Eine Gruppe geht in einem Weg in der Luft über den Wald. <eos>`
- Failed checks: `none`

### 6. MEANING_WRONG

- EN: Two young girls, one blond and the other brunette, jump on a green couch in a bright, sun drenched room.
- Reference: `Zwei kleine Mädchen, eins blond und eins brünett, springen auf einer grünen Couch in einem hellen, sonnendurchfluteten Zimmer. <eos>`
- Output: `Zwei kleine Männer, ein grünen Jungen, und ein grünen Couch auf einem grünen Sofa spielen. <eos>`
- Failed checks: `none`

### 7. PARTIAL

- EN: An old man with a mustache is sitting down holding a gun and smiling.
- Reference: `Ein sitzender alter Mann mit Schnauzbart hält ein Gewehr und lächelt. <eos>`
- Output: `Ein alter Mann mit Schnurrbart sitzt mit einer Schusswaffe und lächelt eine Schusswaffe. <eos>`
- Failed checks: `none`

### 8. REPEATED

- EN: A young man playing an electric guitar while sitting on the sidewalk.
- Reference: `Ein junger Mann sitzt auf dem Gehsteig und spielt E-Gitarre. <eos>`
- Output: `Ein junger Mann spielt auf dem Bürgersteig und spielt auf dem Bürgersteig. <eos>`
- Failed checks: `no_repetition`

### 9. GRAMMAR_BAD

- EN: A man wearing glasses and a blue jacket is smiling while men behind him are cooking on a grill.
- Reference: `Ein Mann mit Brille und blauer Jacke lächelt, während Männer hinter ihm auf einem Grill kochen. <eos>`
- Output: `Ein Mann mit Brille und lächelt ein lächelt, während ein Mädchen zusieht. <eos>`
- Failed checks: `none`

### 10. PARTIAL

- EN: A little girl sits in a highchair, looking unhappy.
- Reference: `Ein kleines Mädchen sitzt in einem Hochstuhl und schaut unglücklich drein. <eos>`
- Output: `Ein kleines Mädchen sitzt in einem Hochstuhl und schaut aus. <eos>`
- Failed checks: `none`

### 11. GRAMMAR_BAD

- EN: There is a construction site with a backhoe and a man with a shovel.
- Reference: `Eine Baustelle mit einem Bagger und einem Mann mit einer Schaufel ist zu sehen. <eos>`
- Output: `Eine Baustelle steht mit einem Bauen und ein Mann auf ein Mann mit einem Mann und einer Schaufel. <eos>`
- Failed checks: `none`

### 12. GRAMMAR_BAD

- EN: An Asian man lies on a tiled floor with two children, using old clothes for pillows.
- Reference: `Ein asiatischer Mann liegt mit zwei Kindern auf einem Fliesenboden und verwendet alte Kleidung als Kissen. <eos>`
- Output: `Ein asiatischer Mann liegt auf einem gekleidetenenen und zwei Kinder, die auf einem alten Lieder. <eos>`
- Failed checks: `none`

### 13. REPEATED

- EN: A woman with short blond-hair rises from a chair as another woman in a burgundy shirt laughs.
- Reference: `Eine Frau mit kurzen blonden Haaren steht von einem Stuhl auf, während eine andere Frau in einem burgunderroten Oberteil lacht. <eos>`
- Output: `Eine Frau mit kurzem Haar, die einen anderen Frau mit einem anderen Frau mit kurzen Bikini schaut. <eos>`
- Failed checks: `no_repetition`

### 14. GRAMMAR_BAD

- EN: A group of people are eating in a restaurant with a mural of a lady shopping behind them.
- Reference: `Eine Gruppe von Menschen isst in einem Restaurant, hinter ihnen ist ein Wandbild von einer Dame beim Einkaufen. <eos>`
- Output: `Eine Gruppe, die ein Einkaufenster mit einem Restaurant vor einem Einkaufswagen. <eos>`
- Failed checks: `none`

### 15. GRAMMAR_BAD

- EN: A person on a motorcycle popping a wheelie in a parkinglot.
- Reference: `Ein Mensch auf einem Motorrad fährt auf einem Parkplatz nur auf dem Hinterrad. <eos>`
- Output: `Eine Person auf einem Motorrad lächelndlicher von einem Parkplatz einen Parkplatz. <eos>`
- Failed checks: `none`

### 16. PARTIAL

- EN: A child is jumping into the water next to a pile of seaweed.
- Reference: `Ein Kind springt neben einem Haufen Seetang ins Wasser. <eos>`
- Output: `Ein Kind springt neben einem Haufen ins Wasser. <eos>`
- Failed checks: `none`

### 17. PARTIAL

- EN: People skate in an urban outdoor ice skating rink
- Reference: `Menschen fahren Schlittschuh auf einer Outdoor-Eislaufbahn in einer Stadt. <eos>`
- Output: `Leute in einer städtischen Umgebung auf einer städtischen Wettbahn. <eos>`
- Failed checks: `none`

### 18. MEANING_WRONG

- EN: A man demonstrating how a computer system works.
- Reference: `Ein Mann zeigt, wie ein Computersystem funktioniert. <eos>`
- Output: `Ein Mann kommt bei einem Computerbildschirm. <eos>`
- Failed checks: `none`

### 19. MEANING_WRONG

- EN: Two old men with hats are standing in between cars with their accordions.
- Reference: `Zwei alte Männer mit Hüten stehen mit Akkordeons zwischen Autos. <eos>`
- Output: `Zwei alte Männer mit Hüten und mehreren zwischen Baum mit ihre anderen. <eos>`
- Failed checks: `none`

### 20. REPEATED

- EN: A brindle-coated dog is growling at a jumping brown dog with purple collar inside a park enclosure.
- Reference: `In einem Park knurrt ein gestromerter Hund einen springenden braunen Hund mit violettem Halsband an. <eos>`
- Output: `Ein gefroamerikanischer Hund mit einem braunen Hund, der in einem braunen Hund mit einem großen Hund mit einem roten Halsband läuft. <eos>`
- Failed checks: `no_repetition`

### 21. GRAMMAR_BAD

- EN: Two men fighting while playing frisbee.
- Reference: `Zwei Männer, die Frisbee spielen und miteinander kämpfen. <eos>`
- Output: `Zwei Männer kämpfen spielen, während eine Frisbee. <eos>`
- Failed checks: `none`

### 22. PARTIAL

- EN: A man in a black outfit poses in front of the eiffel tower.
- Reference: `Ein Mann mit schwarzem Outfit posiert vor dem Eiffelturm. <eos>`
- Output: `Ein Mann in schwarzem Outfit posiert vor dem anderen Mann. <eos>`
- Failed checks: `none`

### 23. MEANING_WRONG

- EN: Two men beating on drums and one man blowing a horn sitting outside.
- Reference: `Zwei Männer schlagen Trommeln und ein Mann bläst ein Horn; sie sitzen im Freien. <eos>`
- Output: `Zwei Männer sitzen und ein Mann, ein Mann sitzen draußen im Freien und einander. <eos>`
- Failed checks: `none`

### 24. PARTIAL

- EN: A little girl is sitting in the grass balancing a rock on her arm.
- Reference: `Ein kleines Mädchen sitzt im Gras und balanciert einen Stein auf dem Arm. <eos>`
- Output: `Ein kleines Mädchen sitzt auf dem Gras und fährt einen Felsen. <eos>`
- Failed checks: `none`

### 25. GOOD

- EN: A girl with a pink striped shirt is walking up a set of stone stairs.
- Reference: `Ein Mädchen mit einem rosafarbenen gestreiften Hemd geht eine Steintreppe hinauf. <eos>`
- Output: `Ein Mädchen mit einem pinkfarbenen Hemd geht eine Treppe hoch. <eos>`
- Failed checks: `none`

### 26. PARTIAL

- EN: A female is working in a laboratory with science equipment.
- Reference: `Eine weibliche Person arbeitet in einem Labor mit Forschungsausrüstung. <eos>`
- Output: `Eine weibliche Person arbeitet mit einem Labor. <eos>`
- Failed checks: `none`

### 27. GOOD

- EN: A blond lady in a pink shirt is singing in front of a brick wall.
- Reference: `Eine blonde Dame in pinkfarbenem Hemd singt vor einer Ziegelmauer. <eos>`
- Output: `Eine blonde Dame in pinkfarbenem Hemd singt vor einer Ziegelmauer. <eos>`
- Failed checks: `none`

### 28. PARTIAL

- EN: Child in orange jacket and a helmet playing in the snow.
- Reference: `Ein Kind mit einer orangefarbenen Jacke und einem Helm spielt im Schnee. <eos>`
- Output: `Kind in orangefarbener Jacke und Helm spielt im Schnee. <eos>`
- Failed checks: `none`

### 29. GRAMMAR_BAD

- EN: Urban Tree worker pruning a tree while suspended by a harness.
- Reference: `Städtische Baumarbeiter sind in Geschirren aufgehängt und stutzen einen Baum. <eos>`
- Output: `Ein Arbeiter, der einen Baumverkommt, während eine verwirrachsstet, während ein Gesicht von einem Lörtlichen. <eos>`
- Failed checks: `none`

### 30. MEANING_WRONG

- EN: A man dressed as a cook enjoys a meal and bottle of wine in an empty restaurant.
- Reference: `Ein als Koch gekleideter Mann in einem leeren Restaurant genießt eine Mahlzeit und eine Flasche Wein. <eos>`
- Output: `Ein Mann und Küche sich an einem leeren Gegelkommenstand und bereitet ein Essen. <eos>`
- Failed checks: `none`
