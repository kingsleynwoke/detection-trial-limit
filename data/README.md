# Crack records

Our transcription of two tables in Rummel, Rathke, Todd and Mullen, MCR-75-212 (1975), [NASA document 19760007387](https://ntrs.nasa.gov/citations/19760007387).

A single integer begins a PDF page of the scan. Other lines give the crack number, the crack length in thousandths of an inch, and one digit per procedure: how many of the three operators missed the crack. A triple dash marks cracks without observations. They are left out.

- `III4.txt`: 139 cracks in stiffened panels, procedures P1 P2 P3 U1 U2 E1 E2.
- `weld.txt`: 238 cracks in welded panels, procedures P1 P2 P3.

Page numbers and reading notes are in the companion repository [repeated-inspection-bounds](https://github.com/kingsleynwoke/repeated-inspection-bounds/tree/main/source).

## Second experiment
- `cracks_1974.csv`: 311 cracks of Rummel, Todd, Frecska and Rathke, NASA CR-2369 (1974), [NASA document 19740009172](https://ntrs.nasa.gov/citations/19740009172). Sequences 1 to 3; X, P, U, D, E stand for X-ray, penetrant, ultrasonic (two columns) and eddy current (U is the ultrasonic length and D the ultrasonic depth reading; D is not used); 1 means found by operator 1, 2 or 3.
- `second_laboratory.csv`: result of one later inspection of 266 of these cracks by Convair (Anderson, DeLacy and Stewart, NASA CR-128946, 1973), [NASA document 19730016174](https://ntrs.nasa.gov/citations/19730016174). The linking programs are in the companion repository.
