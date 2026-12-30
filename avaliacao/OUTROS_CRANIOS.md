# Avaliação em outros crânios

Avaliação do `forensics3d` 0.2.1 em nove crânios de repositórios públicos, em baixa resolução, e em landmarks de 177 indivíduos de quatro espécies. As malhas e os landmarks não são distribuídos com o programa.

## Crânios usados

| Crânio | Origem | Resolução e observações |
|---|---|---|
| Humano, sexo não informado | Pacote R Arothron | Malha reduzida a 40.000 faces |
| Homem adulto | BodyParts3D 4.0, pelo repositório vatrion360/craniorecon | Ossos separados, unidos com voxel de 1 mm |
| Mulher, 59 anos | Visible Human Project, pelo repositório snovakow/VisibleHuman | Voxel original de 4 mm; face incompleta |
| Homem, 72 anos | Mesma fonte; cabeça adicional | Voxel de 1,2 mm; perda dentária; mandíbula e vértebras presentes |
| Gorila, chimpanzé, orangotango | muratmaga/Hominoid_Skulls | Modelos médios de 38, 23 e 30 crânios, com 41 landmarks |
| Babuíno | SlicerMorph/SampleData | Voxel de 0,7 mm |
| Cão | Cornell University (DOI 10.18563/journal.m3.276), pelo repositório kittiphopfeem-cloud/vet-atlas-canine-skull | Arquivo sem escala física; ajustado a 200 mm |

Landmarks individuais: 22 gorilas, 11 chimpanzés, 18 orangotangos (41 pontos cada) e 126 camundongos (55 pontos), do SlicerMorph/SampleData. Dados do Visible Human: cortesia da U.S. National Library of Medicine. Alguns repositórios não declaram licença; confirme as condições de uso antes de publicar imagens ou malhas.

Nenhum crânio de criança pôde ser obtido. Os modelos infantis localizados (Dryad 10.5061/dryad.p4p62; cuMIP/normativeCranialGrowth, de 0 a 10 anos) não estavam acessíveis no ambiente usado.

## Medidas e quebra virtual

Nos nove crânios, com 12 sementes de Voronoi e sementes aleatórias de 1 a 3, o erro relativo de volume ficou abaixo de 10^-14 e o de área externa abaixo de 10^-5. Todos os fragmentos foram estanques, e duas execuções com a mesma semente geraram malhas idênticas.

Nos oito crânios em que foi aplicado, o reparo com voxel de 1 mm reduziu a área em 2% a 24%. A maior perda ocorreu no cão (24%), no chimpanzé (20%) e no orangotango (19%), cujas paredes ósseas são mais finas. Para crânios desse porte, use voxel menor.

## MNI com pessoas diferentes

Fragmentos dos quatro crânios humanos foram misturados. Cada crânio serviu de referência uma vez, e os fragmentos vieram somente dos outros três. São 10 sementes de Voronoi por crânio e 40 misturas por linha.

| Indivíduos | Fragmentos preservados | MNI médio | MNI correto | MNI acima | Zonas, correto | Zonas, acima | Não posicionados |
|---|---|---|---|---|---|---|---|
| 1 | 100% | 1,05 | 95% | 5% | 80% | 20% | 36% |
| 1 | 60% | 1,02 | 98% | 2% | 90% | 10% | 35% |
| 1 | 30% | 1,00 | 100% | 0% | 100% | 0% | 25% |
| 2 | 100% | 2,08 | 92% | 8% | 80% | 20% | 30% |
| 2 | 60% | 1,98 | 98% | 0% | 82% | 5% | 33% |
| 2 | 30% | 1,77 | 78% | 0% | 55% | 0% | 25% |
| 3 | 100% | 3,02 | 98% | 2% | 70% | 30% | 32% |
| 3 | 60% | 2,95 | 85% | 5% | 72% | 2% | 31% |
| 3 | 30% | 2,23 | 28% | 0% | 25% | 0% | 32% |

Houve 13 conflitos falsos em 10.049 pares de fragmentos da mesma pessoa.

Os 80 pontos homólogos foram transferidos do primeiro crânio aos demais por registro não rígido, ancorado em 6 a 10 pontos anatômicos marcados sobre imagens. A marcação não foi feita por especialista. Como só há quatro crânios, as 360 misturas repetem as mesmas pessoas com quebras diferentes e não representam 360 amostras independentes.

## MNI em grandes primatas

O modelo médio de cada espécie foi deformado até os 41 landmarks de indivíduos reais. São 30 misturas por linha, somadas as três espécies.

| Indivíduos | Fragmentos preservados | Correto, 80 pontos | Não posicionados | Correto, 41 landmarks anatômicos | Não posicionados |
|---|---|---|---|---|---|
| 1 | 100% | 100% | 20% | 100% | 82% |
| 1 | 60% | 100% | 21% | 100% | 82% |
| 3 | 100% | 100% | 18% | 80% | 81% |
| 3 | 60% | 90% | 20% | 27% | 82% |
| 5 | 100% | 100% | 18% | 33% | 83% |
| 5 | 60% | 47% | 19% | 0% | 81% |

Nenhuma das 180 misturas teve MNI acima do real. Os 80 pontos são transportados pela própria deformação, o que favorece o resultado. Com os 41 landmarks anatômicos, cerca de quatro em cada cinco fragmentos não têm pontos suficientes para o posicionamento. Um protocolo para material fragmentado precisa de semilandmarks distribuídos por toda a superfície.

## Reconstrução de landmarks em outras espécies

Validação cruzada por indivíduo, com perda de uma região contígua. Erro médio em mm; no camundongo, em porcentagem da maior distância entre landmarks, porque a unidade do arquivo não pôde ser confirmada.

| Espécie | Indivíduos | Perda | Atlas | Média do atlas | TPS | Cobertura do intervalo de 95% |
|---|---|---|---|---|---|---|
| Gorila | 22 | 8 de 41 | 4,09 | 9,26 | 4,15 | 96% |
| Gorila | 22 | 16 de 41 | 6,38 | 10,27 | 7,61 | 90% |
| Gorila | 22 | 25 de 41 | 6,80 | 11,27 | 9,15 | 96% |
| Orangotango | 18 | 8 de 41 | 3,72 | 6,36 | 3,33 | 98% |
| Orangotango | 18 | 16 de 41 | 4,86 | 7,04 | 5,47 | 94% |
| Orangotango | 18 | 25 de 41 | 5,68 | 8,25 | 7,40 | 98% |
| Chimpanzé | 11 | 8 de 41 | 3,29 | 4,40 | 2,63 | 78% |
| Chimpanzé | 11 | 16 de 41 | 4,14 | 5,01 | 4,95 | 76% |
| Chimpanzé | 11 | 25 de 41 | 5,57 | 5,27 | 5,92 | 75% |
| Camundongo | 126 | 11 de 55 | 1,7% | 2,5% | 3,8% | 95% |
| Camundongo | 126 | 22 de 55 | 1,5% | 2,8% | 5,9% | 94% |
| Camundongo | 126 | 33 de 55 | 2,2% | 3,7% | 8,5% | 93% |

Com perda pequena e poucos indivíduos, o TPS tem erro semelhante ou menor que o do atlas. No chimpanzé, a cobertura ficou em torno de 76%, porque a calibração interna exige ao menos dez indivíduos de treino em cada divisão e a amostra tem onze. Com menos de cerca de 20 indivíduos, os intervalos devem ser lidos com cautela.

## Falhas encontradas e corrigidas

1. `mni` era interrompido quando nenhum fragmento podia ser posicionado. Agora informa MNI igual a 1 e lista os fragmentos não posicionados.
2. `atlas`, `reconstruct` e `evaluate`, sem o arquivo de pares bilaterais, incluíam crânios refletidos com os lados trocados e deformavam a média. Agora a simetria só é usada quando há pares. Atlas gerados sem `--pairs` em versões anteriores devem ser refeitos. Os resultados já publicados no README usaram pares e não mudam.
