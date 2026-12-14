# 1. Tørrkøyring over alle 20 fylke (sjekkar modellar + viser tal bilete per fylke)
#./scripts/run_muni_ensemble.sh --dry-run

# 2. (Valfritt) Rask CPU-klassifisering først utan LLM (~1–2 min for alle 27 466 hovud-/kretslistene)
#./scripts/run_muni_ensemble.sh --classify-only

# 3. Prøvekøyr eitt enkelt fylke (t.d. Finnmark = 20, 656 bilete) eller nokre kommunar
#./scripts/run_muni_ensemble.sh --county 20
#./scripts/run_muni_ensemble.sh --knr 0204 1555

# 4. Full køyring over alle 700 kommunar (fylke for fylke, 3 av 5 modellar parallelt + samrøyst)
./scripts/run_muni_ensemble.sh --retry-errors

# 5. Dersom du òg vil køyre absolutt alle andre lister i muni (unntatt 09sammendrag)
#./scripts/run_muni_ensemble.sh --all-lists
