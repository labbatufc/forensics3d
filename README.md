# forensics3d

Segmentação, medidas, registro, quebra virtual, reconstrução de landmarks e número mínimo de indivíduos (MNI) em ossos 3D, por linha de comando.

Uso em pesquisa. Os resultados não substituem exame pericial.

## Instalação

Requer [uv](https://docs.astral.sh/uv/) e Git:

```
git clone https://github.com/labbatufc/forensics3d
cd forensics3d
uv sync
uv run pytest
uv run forensics3d --help
```

Não é preciso instalar o 3D Slicer.

## Convenções

- Unidades em mm e coordenadas LPS. Arquivos `.mrk.json` e `.fcsv` em RAS são convertidos na leitura.
- Malhas em `.stl`, `.ply`, `.obj` ou `.vtp`. Malhas são lidas como LPS; STL não informa unidade, confira se está em mm.
- Cada comando imprime o resultado em JSON.
- O volume só é informado quando a malha é estanque.

## Comandos

| Comando | Função | Origem no Slicer |
|---|---|---|
| `segment` | Tomografia para malha | Segment Editor (Threshold, Islands, Smoothing) |
| `measure` | Área, volume e verificação da malha | SegmentStatistics |
| `clean` | Limpeza, redução, suavização, fechamento de furos | SurfaceToolbox |
| `mirror` | Espelhamento | SurfaceToolbox |
| `register`, `apply` | Alinhamento por landmarks | FiducialRegistration, Transforms |
| `curve` | Comprimento de curva | Markups |
| `fracture` | Quebra virtual | Próprio |
| `atlas`, `reconstruct`, `evaluate` | Landmarks ausentes | Próprio |
| `mni` | Número mínimo de indivíduos | Próprio |
| `mixture` | Mistura sintética com gabarito | Próprio |

## Exemplo

```
uv run forensics3d segment pasta_dicom --lower 300 -o cranio.ply
uv run forensics3d clean cranio.ply --voxel 1 -o cranio_fechado.ply
uv run forensics3d measure cranio_fechado.ply
uv run forensics3d fracture cranio_fechado.ply --seed 1 --pieces 12 --points 4096 -o quebra_seed1

uv run forensics3d atlas treino/ --pairs pares.csv -o atlas.json
uv run forensics3d reconstruct atlas.json fragmento.mrk.json --distances ild.csv -o completo.mrk.json
uv run forensics3d evaluate treino/ --pairs pares.csv --repeats 20

uv run forensics3d mixture cranio_fechado.ply --individuals 3 --survival 0.6 -o mistura
uv run forensics3d mni mistura/referencia.ply mistura/referencia.mrk.json mistura/fragmentos -o mni.json
```

O limiar 300 é ilustrativo e deve ser definido para cada protocolo de aquisição. `treino/` contém um arquivo de landmarks por indivíduo, com os mesmos nomes em todos. `pares.csv` lista os landmarks bilaterais, um par por linha, sem cabeçalho: `zigio_d,zigio_e`. Sem `--pairs`, o atlas não usa a simetria do crânio.

Para o `mni`, cada fragmento precisa de um arquivo de landmarks com o mesmo nome da malha (`frag1.ply` e `frag1.mrk.json`), e os nomes dos landmarks devem existir na referência. São necessários ao menos três por fragmento, bem distribuídos.

## Métodos

**Quebra virtual.** Voronoi 3D com métrica anisotrópica constante (`--stretch`). As sementes são sorteadas na superfície com probabilidade inversamente proporcional à espessura local. As fronteiras são planas. O modelo é geométrico: não simula a mecânica da fratura nem representa explicitamente os pilares de reforço craniofacial, considerados apenas por meio da espessura. Lascas menores que `--min-volume` não são gravadas, mas constam do relatório. O índice de fragmentação é 1 - soma(p²), com p igual à fração de volume de cada fragmento.

**Reconstrução.** Modelo gaussiano por componentes principais, após Procrustes sem escala, com os indivíduos espelhados incluídos no ajuste. Forma e pose são estimadas em conjunto. O raio de 95% é o maior semieixo do elipsoide de incerteza, calibrado por validação cruzada interna. O TPS e o espelhamento simples entram em `evaluate` como métodos de comparação.

**MNI.** Cada fragmento é posicionado sobre um crânio de referência por seus landmarks e refinado por ICP com escala entre 0,85 e 1,15. Dois fragmentos entram em conflito quando cobrem a mesma região anatômica em pelo menos 3 cm² e 5% do menor deles, descontada uma faixa de 10 mm junto às bordas. O MNI é o menor número de grupos sem conflito interno. Quando esse número não pode ser provado, `exato_para_os_conflitos` é falso e o relatório informa também um limite superior para o agrupamento. Fragmentos sem landmarks suficientes ou com posição incerta ficam em `nao_posicionados` e não entram na conta; devem ser examinados à parte. Os grupos do relatório são compatíveis entre si, o que não demonstra que pertençam à mesma pessoa. `--mirror` acrescenta a distância entre fragmentos de lados opostos, sem efeito sobre o MNI. A contagem por zonas divide a referência em 20 regiões e serve de comparação.

**Reparo por voxels.** `clean --voxel` altera a malha. No crânio de teste, com voxel de 1 mm, a área passou de 2.102 para 1.997 cm². Prefira o menor voxel viável e registre o valor usado.

## Testes realizados

**Quebra.** Crânio humano do pacote R Arothron, reparado com voxel de 1 mm, 12 sementes de Voronoi, sementes aleatórias de 1 a 5: erro relativo de volume abaixo de 10^-14 e de área externa abaixo de 10^-8. Duas execuções com `--seed 1` geraram malhas idênticas.

**Landmarks.** 80 crânios do pacote R Morpho, com 10 landmarks da região nasal. Validação cruzada por indivíduo, 20 repetições. Erro médio em mm, com IC 95% entre indivíduos:

| Perda | Ocultos | Atlas (`ssm`) | Média do atlas | TPS | Cobertura do intervalo de 95% |
|---|---|---|---|---|---|
| Região contígua | 4 de 10 | 3,12 (2,83-3,47) | 4,26 (3,90-4,63) | 6,05 (5,50-6,64) | 96,1% |
| Região contígua | 5 de 10 | 5,88 (5,35-6,46) | 6,39 (5,90-6,88) | 31,51 (28,56-34,70) | 95,5% |
| Região contígua | 6 de 10 | 8,33 (7,59-9,15) | 8,71 (7,96-9,53) | 38,41 (35,19-42,02) | 96,6% |
| Ao acaso | 4 de 10 | 1,74 (1,64-1,84) | 2,53 (2,37-2,69) | 2,59 (2,42-2,75) | 96,4% |
| Ao acaso | 5 de 10 | 1,90 (1,80-2,01) | 2,65 (2,49-2,81) | 3,55 (3,28-3,81) | 96,8% |
| Ao acaso | 6 de 10 | 2,29 (2,16-2,43) | 2,97 (2,80-3,14) | 9,98 (8,26-12,19) | 96,9% |

Esses valores valem para dez pontos do nariz ósseo e não devem ser estendidos ao crânio completo. A inclusão da simetria alterou pouco o erro nessa amostra.

**MNI.** Misturas sintéticas geradas do crânio do pacote Arothron, com variação simulada de tamanho (desvio de 4%) e forma (desvio de 3 mm), 10 sementes de Voronoi por indivíduo, 80 landmarks artificiais e ruído de marcação de 1 mm. São 20 misturas por linha, com sementes aleatórias diferentes das usadas para ajustar os limiares:

| Indivíduos | Fragmentos preservados | MNI médio | MNI correto | MNI acima | Zonas, média | Zonas, correto | Zonas, acima | Não posicionados |
|---|---|---|---|---|---|---|---|---|
| 1 | 100% | 1,05 | 95% | 5% | 1,55 | 45% | 55% | 24 de 202 |
| 1 | 60% | 1,00 | 100% | 0% | 1,25 | 75% | 25% | 18 de 119 |
| 1 | 30% | 1,00 | 100% | 0% | 1,20 | 80% | 20% | 9 de 74 |
| 2 | 100% | 2,00 | 100% | 0% | 2,80 | 20% | 80% | 39 de 405 |
| 2 | 60% | 2,00 | 100% | 0% | 2,20 | 80% | 20% | 22 de 234 |
| 2 | 30% | 1,70 | 70% | 0% | 1,65 | 65% | 0% | 21 de 127 |
| 3 | 100% | 3,00 | 100% | 0% | 3,85 | 15% | 85% | 69 de 606 |
| 3 | 60% | 3,00 | 100% | 0% | 3,20 | 60% | 30% | 44 de 369 |
| 3 | 30% | 2,45 | 50% | 0% | 2,25 | 30% | 0% | 12 de 173 |
| 5 | 100% | 5,05 | 95% | 5% | 6,25 | 5% | 95% | 108 de 1.009 |
| 5 | 60% | 4,85 | 85% | 0% | 4,80 | 70% | 5% | 71 de 628 |
| 5 | 30% | 3,80 | 15% | 0% | 3,45 | 5% | 0% | 27 de 297 |

Testes de sensibilidade, com 10 misturas por condição. As três porcentagens correspondem a 100%, 60% e 30% dos fragmentos preservados:

| Condição | MNI correto, 2 indivíduos | MNI correto, 5 indivíduos | Não posicionados |
|---|---|---|---|
| Variação de tamanho e forma em dobro | 100%, 100%, 70% | 100%, 60%, 30% | 159 de 1.370 (12%) |
| 20 sementes por indivíduo | 100%, 100%, 60% | 100%, 90%, 0% | 1.046 de 2.721 (38%) |
| 30 landmarks em vez de 80 | 100%, 90%, 40% | 100%, 30%, 0% | 681 de 1.329 (51%) |

Nenhuma dessas 180 misturas teve MNI acima do número real. O script `avaliacao/avaliar_mni.py` repete as medições.

**Outros crânios.** Medidas e quebra virtual foram testadas em nove crânios: quatro humanos adultos (entre eles uma mulher de 59 anos e um homem de 72), gorila, chimpanzé, orangotango, babuíno e cão. A reconstrução de landmarks foi avaliada também em gorilas, chimpanzés, orangotangos e camundongos. Tabelas, fontes e restrições estão em [avaliacao/OUTROS_CRANIOS.md](avaliacao/OUTROS_CRANIOS.md).

## Limites atuais

- A tabela de MNI acima usa um só crânio com variação simulada. Com fragmentos de quatro crânios humanos de pessoas diferentes, o MNI foi correto em 85% a 98% das misturas com 60% ou mais dos fragmentos preservados. O teste ainda usa quebras virtuais e pontos transferidos por registro. Ver [avaliacao/OUTROS_CRANIOS.md](avaliacao/OUTROS_CRANIOS.md), que inclui primatas, cão e camundongo.
- Nenhum crânio de criança foi avaliado.
- O atlas com menos de cerca de 20 indivíduos tende a informar intervalos de confiança estreitos demais.
- O MNI tende a subestimar o número de indivíduos quando poucos fragmentos são preservados. Conflitos falsos são raros nas simulações, mas podem elevá-lo.
- O MNI não usa idade, tamanho, cor ou estado de preservação, e só trata do crânio.

- As funções equivalentes às do Slicer foram testadas com formas de medidas conhecidas. Falta comparar os resultados com o próprio Slicer.
- O registro denso de malhas (tipo ALPACA ou MeshMonk) não está implementado; o atlas usa landmarks.
- `curve --mode surface` segue as arestas da malha e tende a superestimar o comprimento.

## Licença

Ver `LICENSE` e `THIRD_PARTY_NOTICES.txt`. Os dados de teste citados não são distribuídos com o pacote.
