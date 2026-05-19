# Block Solver

A small Python tool that reads a board image and a set of piece images, parses the current board state and available pieces, then searches for the best placement sequence using a score heuristic.

## What it does

- Detects a board layout from a reference image region
- Parses an 8x8 board grid and whether each board cell is filled
- Extracts up to 3 piece masks from fixed reference ROIs
- Finds valid placements for each piece and chooses the best order using a heuristic
- Prints the final move sequence and step-by-step board visuals in the terminal

## Requirements

- Python 3.x
- OpenCV (`opencv-python`)
- NumPy

## Install dependencies

```bash
python3 -m pip install opencv-python numpy
```

## Usage

Run the solver with an image file argument:

```bash
python3 fullsolver.py images/sec.jpg
```

If you do not pass an image file, the program will print usage instructions.

## Sample images

The `images/` folder contains sample input images, including:

- `images/sec.jpg`
- `images/third.jpg`
- `images/IMG_8934.jpg`

These are the images you can use to test the parser and solver.

## Example run

A real run of the solver on `images/sec.jpg` produces output like this:

```text
Board:
. ■ . . . . . .
. . . . . . . .
. . . . . . . .
■ . . . ■ ■ ■ .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .

Piece 1:
■ ■ ■
. . ■

Piece 2:
. ■
. ■
■ ■

Piece 3:
. . ■
. . ■
■ ■ ■

Best solution:
Score: 834
Piece 1 -> row 0, col 2
Piece 2 -> row 2, col 6
Piece 3 -> row 1, col 1

Initial board:
. ■ . . . . . .
. . . . . . . .
. . . . . . . .
■ . . . ■ ■ ■ .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .

Step 1: Place Piece 1 at row 0, col 2
Piece:
■ ■ ■
. . ■

After placement before clear:
. ■ X X X . . .
. . . . X . . .
. . . . . . . .
■ . . . ■ ■ ■ .
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .

No lines cleared.

Step 2: Place Piece 2 at row 2, col 6
Piece:
. ■
. ■
■ ■

After placement before clear:
. ■ ■ ■ ■ . . .
. . . . ■ . . .
. . . . . . . X
■ . . . ■ ■ ■ X
. . . . . . X X
. . . . . . . .
. . . . . . . .
. . . . . . . .

No lines cleared.

Step 3: Place Piece 3 at row 1, col 1
Piece:
. . ■
. . ■
■ ■ ■

After placement before clear:
. ■ ■ ■ ■ . . .
. . . X ■ . . .
. . . X . . . ■
■ X X X ■ ■ ■ ■
. . . . . . ■ ■
. . . . . . . .
. . . . . . . .
. . . . . . . .

After line clear:
. ■ ■ ■ ■ . . .
. . . ■ ■ . . .
. . . ■ . . . ■
. . . . . . . .
. . . . . . ■ ■
. . . . . . . .
. . . . . . . .
. . . . . . . .

Final board:
. ■ ■ ■ ■ . . .
. . . ■ ■ . . .
. . . ■ . . . ■
. . . . . . . .
. . . . . . ■ ■
. . . . . . . .
. . . . . . . .
. . . . . . . .
```

## Expected output

The script prints:

- the parsed board state
- each parsed piece shape
- the best solution score
- the selected piece placements with row/column coordinates
- a step-by-step board visualization showing placement and line clears

### Example output structure

```text
Board:
. . ■ . . . . .
. . . . ■ . . .
...

Piece 1:
■ ■
■ .

Best solution:
Score: 1234
Piece 1 -> row 2, col 3
Piece 3 -> row 5, col 1

Initial board:
...
```

## Debug output

When running the script, `debug/piece_mask_1.png`, `debug/piece_mask_2.png`, and `debug/piece_mask_3.png` are generated automatically for the extracted piece masks.

## Notes

- The script uses hard-coded reference ROIs and a reference image size (`REF_W = 944`, `REF_H = 2048`).
- The board ROI and piece ROIs are scaled based on the actual input image size.
- The solver tests all permutations of piece order and valid placements for small search space.

## File structure

- `fullsolver.py` — main solver script
- `images/` — sample images for input
- `debug/` — generated mask output and debug artifacts

## Troubleshooting

- If `opencv-python` or `numpy` are missing, install them using pip.
- If the image is not read correctly, verify the input path and confirm the file exists.
- The parser assumes the board and pieces appear in fixed relative regions of the image.
