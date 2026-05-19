import os
import cv2
import numpy as np
from itertools import permutations
import sys


# ============================================================
# Reference image size + ROIs
# ============================================================

REF_W = 944
REF_H = 2048

REF_BOARD_ROI = (73, 485, 817, 840)

REF_PIECE_ROIS = [
    (90, 1450, 190, 230),
    (330, 1450, 260, 230),
    (620, 1440, 260, 260),
]


# ============================================================
# Utility
# ============================================================


def print_shape(board, highlight_cells=None):
    """
    highlight_cells:
        set of (row, col) positions to render differently
    """
    if not board:
        print("(empty)")
        return

    if highlight_cells is None:
        highlight_cells = set()

    for r, row in enumerate(board):
        rendered = []

        for c, cell in enumerate(row):
            if (r, c) in highlight_cells:
                rendered.append("X")
            else:
                rendered.append("■" if cell else ".")

        print(" ".join(rendered))


def trim_piece(piece):
    arr = np.array(piece)

    if arr.size == 0:
        return []

    rows = np.where(arr.any(axis=1))[0]
    cols = np.where(arr.any(axis=0))[0]

    if len(rows) == 0 or len(cols) == 0:
        return []

    return arr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].tolist()


def scale_roi(roi, img_w, img_h):
    x, y, w, h = roi

    sx = img_w / REF_W
    sy = img_h / REF_H

    return (
        int(round(x * sx)),
        int(round(y * sy)),
        int(round(w * sx)),
        int(round(h * sy)),
    )


def get_scaled_rois(img):
    img_h, img_w = img.shape[:2]

    board_roi = scale_roi(REF_BOARD_ROI, img_w, img_h)

    piece_rois = [scale_roi(roi, img_w, img_h) for roi in REF_PIECE_ROIS]

    return board_roi, piece_rois


# ============================================================
# Board parser
# ============================================================



def is_board_cell_filled(cell):
    h, w = cell.shape[:2]

    crop = cell[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    mask = (val > 130) & (sat > 40)

    return np.mean(mask) > 0.25


def parse_board(img, board_roi, size=8):
    x, y, w, h = board_roi
    region = img[y : y + h, x : x + w]

    cell_w = w / size
    cell_h = h / size

    board = []

    for row in range(size):
        parsed_row = []

        for col in range(size):
            x1 = int(col * cell_w)
            y1 = int(row * cell_h)
            x2 = int((col + 1) * cell_w)
            y2 = int((row + 1) * cell_h)

            cell = region[y1:y2, x1:x2]

            parsed_row.append(1 if is_board_cell_filled(cell) else 0)

        board.append(parsed_row)

    return board


# ============================================================
# Piece parser
# ============================================================

def infer_piece_grid_size(crop_w, crop_h, target_cell=50):
    best = None

    for rows in range(1, 6):
        for cols in range(1, 6):
            cell_w = crop_w / cols
            cell_h = crop_h / rows

            ratio = max(cell_w, cell_h) / max(1, min(cell_w, cell_h))

            # reject weird cell sizes
            if cell_w < 35 or cell_w > 70:
                continue
            if cell_h < 35 or cell_h > 70:
                continue
            if ratio > 1.35:
                continue

            score = abs(cell_w - target_cell) + abs(cell_h - target_cell)

            if best is None or score < best[0]:
                best = (score, rows, cols)

    if best is None:
        rows = max(1, round(crop_h / target_cell))
        cols = max(1, round(crop_w / target_cell))
        return rows, cols

    return best[1], best[2]


def build_actual_piece_mask(region):
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)

    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    corner = 25

    bg_pixels = np.vstack(
        [
            lab[:corner, :corner].reshape(-1, 3),
            lab[:corner, -corner:].reshape(-1, 3),
            lab[-corner:, :corner].reshape(-1, 3),
            lab[-corner:, -corner:].reshape(-1, 3),
        ]
    )

    bg_lab = np.median(bg_pixels, axis=0)

    diff = np.linalg.norm(lab.astype(np.float32) - bg_lab.astype(np.float32), axis=2)

    mask = ((diff > 22) & (S > 45) & (V > 95)).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    return mask

def normalize_mask(mask):
    h, w = mask.shape[:2]

    center = mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]

    corners = np.concatenate(
        [
            mask[:20, :20].reshape(-1),
            mask[:20, -20:].reshape(-1),
            mask[-20:, :20].reshape(-1),
            mask[-20:, -20:].reshape(-1),
        ]
    )

    center_white = np.mean(center > 0)
    corner_white = np.mean(corners > 0)

    if corner_white > center_white:
        mask = cv2.bitwise_not(mask)

    return mask

def parse_piece_from_mask(mask, target_cell=50):
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return []

    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()

    crop = mask[min_y:max_y + 1, min_x:max_x + 1]

    h, w = crop.shape[:2]

    rows, cols = infer_piece_grid_size(w, h, target_cell=target_cell)

    parsed = []

    for r in range(rows):
        row = []

        for c in range(cols):
            x1 = int(c * w / cols)
            y1 = int(r * h / rows)
            x2 = int((c + 1) * w / cols)
            y2 = int((r + 1) * h / rows)

            cell = crop[y1:y2, x1:x2]

            ch, cw = cell.shape[:2]
            center = cell[ch//3: 2*ch//3, cw//3: 2*cw//3]

            ratio = np.mean(center > 0)

            row.append(1 if ratio > 0.30 else 0)

        parsed.append(row)

    return trim_piece(parsed)

def parse_piece(img, roi, debug_path=None):
    x, y, w, h = roi
    region = img[y:y+h, x:x+w]

    mask = build_actual_piece_mask(region)
    mask = normalize_mask(mask)

    if debug_path:
        os.makedirs(os.path.dirname(debug_path), exist_ok=True)
        cv2.imwrite(debug_path, mask)

    # piece block size scales with image width
    target_cell = img.shape[1] * 0.053

    return parse_piece_from_mask(mask, target_cell=target_cell)

def parse_game_image(image_path, debug=False):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    board_roi, piece_rois = get_scaled_rois(img)

    board = parse_board(img, board_roi, size=8)

    pieces = []

    for i, roi in enumerate(piece_rois):
        debug_path = f"debug/piece_mask_{i + 1}.png" if debug else None
        piece = parse_piece(img, roi, debug_path=debug_path)
        pieces.append(piece)

    return board, pieces


# ============================================================
# Solver
# ============================================================


def can_place(board, piece, row, col):
    board_rows = len(board)
    board_cols = len(board[0])

    piece_rows = len(piece)
    piece_cols = len(piece[0])

    if row + piece_rows > board_rows:
        return False

    if col + piece_cols > board_cols:
        return False

    for r in range(piece_rows):
        for c in range(piece_cols):
            if piece[r][c] == 1 and board[row + r][col + c] == 1:
                return False

    return True


def place_piece(board, piece, row, col):
    new_board = [r[:] for r in board]

    for r in range(len(piece)):
        for c in range(len(piece[0])):
            if piece[r][c] == 1:
                new_board[row + r][col + c] = 1

    return clear_lines(new_board)


def clear_lines(board):
    rows = len(board)
    cols = len(board[0])

    full_rows = [r for r in range(rows) if all(board[r][c] == 1 for c in range(cols))]

    full_cols = [c for c in range(cols) if all(board[r][c] == 1 for r in range(rows))]

    if not full_rows and not full_cols:
        return board

    new_board = [r[:] for r in board]

    for r in full_rows:
        for c in range(cols):
            new_board[r][c] = 0

    for c in full_cols:
        for r in range(rows):
            new_board[r][c] = 0

    return new_board


def count_blocks(piece):
    return sum(sum(row) for row in piece)


def count_filled(board):
    return sum(sum(row) for row in board)


def count_holes(board):
    rows = len(board)
    cols = len(board[0])

    holes = 0

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == 0:
                neighbors = 0

                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr = r + dr
                    nc = c + dc

                    if 0 <= nr < rows and 0 <= nc < cols:
                        neighbors += board[nr][nc]

                if neighbors >= 3:
                    holes += 1

    return holes


def largest_empty_area(board):
    rows = len(board)
    cols = len(board[0])

    visited = [[False] * cols for _ in range(rows)]
    best = 0

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == 0 and not visited[r][c]:
                stack = [(r, c)]
                visited[r][c] = True
                area = 0

                while stack:
                    cr, cc = stack.pop()
                    area += 1

                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr = cr + dr
                        nc = cc + dc

                        if (
                            0 <= nr < rows
                            and 0 <= nc < cols
                            and board[nr][nc] == 0
                            and not visited[nr][nc]
                        ):
                            visited[nr][nc] = True
                            stack.append((nr, nc))

                best = max(best, area)

    return best


def lines_cleared(before, after):
    before_filled = count_filled(before)
    after_filled = count_filled(after)

    # Not exact line count, but good score signal.
    return max(0, before_filled - after_filled)


def score_board(before, after):
    cleared_bonus = lines_cleared(before, after) * 1000
    empty_area_bonus = largest_empty_area(after) * 8
    holes_penalty = count_holes(after) * 25
    filled_penalty = count_filled(after) * 2

    return cleared_bonus + empty_area_bonus - holes_penalty - filled_penalty


def get_valid_moves(board, piece):
    moves = []

    if not piece:
        return moves

    board_rows = len(board)
    board_cols = len(board[0])

    piece_rows = len(piece)
    piece_cols = len(piece[0])

    for r in range(board_rows - piece_rows + 1):
        for c in range(board_cols - piece_cols + 1):
            if can_place(board, piece, r, c):
                moves.append((r, c))

    return moves


def solve(board, pieces):
    best_solution = None
    best_score = -float("inf")

    indexed_pieces = list(enumerate(pieces))

    for order in permutations(indexed_pieces):
        search_result = search_sequence(board, order, [])

        if search_result is None:
            continue

        score, moves, final_board = search_result

        if score > best_score:
            best_score = score
            best_solution = {
                "score": score,
                "moves": moves,
                "final_board": final_board,
            }

    return best_solution


def search_sequence(board, ordered_pieces, moves_so_far):
    if not ordered_pieces:
        return score_board(board, board), moves_so_far, board

    piece_index, piece = ordered_pieces[0]

    valid_moves = get_valid_moves(board, piece)

    if not valid_moves:
        return None

    best_result = None
    best_score = -float("inf")

    for row, col in valid_moves:
        next_board = place_piece(board, piece, row, col)

        result = search_sequence(
            next_board,
            ordered_pieces[1:],
            moves_so_far
            + [
                {
                    "piece": piece_index + 1,
                    "row": row,
                    "col": col,
                    "shape": piece,
                }
            ],
        )

        if result is None:
            continue

        _, result_moves, final_board = result

        score = score_board(board, next_board) + score_board(next_board, final_board)

        if score > best_score:
            best_score = score
            best_result = (score, result_moves, final_board)

    return best_result


def print_solution_step_by_step(board, solution):
    current = [r[:] for r in board]

    print("\nInitial board:")
    print_shape(current)

    for step, move in enumerate(solution["moves"], start=1):
        piece = move["shape"]
        row = move["row"]
        col = move["col"]

        print(f"\nStep {step}: Place Piece {move['piece']} at row {row}, col {col}")

        print("Piece:")
        print_shape(piece)

        placed = [r[:] for r in current]

        # Track newly placed cells
        new_piece_cells = set()

        for r in range(len(piece)):
            for c in range(len(piece[0])):
                if piece[r][c] == 1:
                    br = row + r
                    bc = col + c

                    placed[br][bc] = 1
                    new_piece_cells.add((br, bc))

        print("\nAfter placement before clear:")
        print_shape(placed, highlight_cells=new_piece_cells)

        cleared = clear_lines(placed)

        if cleared != placed:
            print("\nAfter line clear:")
            print_shape(cleared)
        else:
            print("\nNo lines cleared.")

        current = cleared

    print("\nFinal board:")
    print_shape(current)


# ============================================================
# Main
# ============================================================


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("python solver.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    board, pieces = parse_game_image(image_path, debug=True)

    print("Board:")
    print_shape(board)

    for i, piece in enumerate(pieces, start=1):
        print(f"\nPiece {i}:")
        print_shape(piece)

    solution = solve(board, pieces)

    if solution is None:
        print("\nNo solution found.")
    else:
        print("\nBest solution:")
        print("Score:", solution["score"])

        for move in solution["moves"]:
            print(
                f"Piece {move['piece']} "
                f"-> row {move['row']}, col {move['col']}"
            )

        print_solution_step_by_step(board, solution)