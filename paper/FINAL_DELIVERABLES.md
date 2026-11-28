# Final Deliverables - IEEE Paper

**Date:** 2026-10-14
**Project:** Desk-Level Object Integrity Monitoring using YOLO and Spatial Heatmaps

---

## 1. Final LaTeX Source File

**File:** `paper/ieee_desk_object_integrity_paper_final.tex`

**Features:**
- Complete IEEE conference paper structure
- TikZ architecture diagram (Figure 1) - created based on actual project architecture
- 7 figures with professional captions
- 2 tables with verified data
- 8 genuine academic references
- Placeholder authors (Author One, Author Two, Author Three) - you can edit these directly in the LaTeX file
- All internal JSON file references removed
- All local file paths removed
- Professional IEEE formatting
- All verified results preserved
- All limitations explicitly stated

**Author placeholders (lines 15-27):**
```latex
\author{
\IEEEauthorblockN{Author One}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering}\\
\textit{Veltech University}\\
Chennai, India\\
email@veltech.edu.in}
\and
\IEEEauthorblockN{Author Two}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering}\\
\textit{Veltech University}\\
Chennai, India\\
email@veltech.edu.in}
\and
\IEEEauthorblockN{Author Three}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering}\\
\textit{Veltech University}\\
Chennai, India\\
email@veltech.edu.in}
}
```

**To edit authors:** Open the LaTeX file and replace "Author One", "Author Two", "Author Three" with actual names, and "email@veltech.edu.in" with actual email addresses.

---

## 2. Figure Files

**Directory:** `paper/figures/`

**Files included:**
1. `frame_extraction_grid.jpg` - Milestone 1 contact sheet
2. `detection_grid.jpg` - Milestone 2 contact sheet (0 detections)
3. `tracking_grid.jpg` - Milestone 3 contact sheet (tracking visualizations)
4. `object_heatmap.jpg` - Object heatmap from scenario
5. `person_heatmap.jpg` - Person heatmap from scenario
6. `evidence_moved.jpg` - Evidence frame for stapler moved event
7. `evidence_removal.jpg` - Evidence frame for phone removal event

**Architecture diagram:** Created using TikZ in LaTeX (Figure 1), no separate image file needed.

---

## 3. Compilation Instructions

**Option A: Using pdflatex (Windows)**
```bash
cd "C:\Users\raaji\OneDrive\Desktop\IEEE PROJECT\paper"
pdflatex ieee_desk_object_integrity_paper_final.tex
bibtex ieee_desk_object_integrity_paper_final
pdflatex ieee_desk_object_integrity_paper_final.tex
pdflatex ieee_desk_object_integrity_paper_final.tex
```

**Option B: Using Overleaf**
1. Upload `ieee_desk_object_integrity_paper_final.tex` to Overleaf
2. Upload all figure files to the project folder
3. Select compiler: pdfLaTeX
4. Click Recompile

**Option C: Using TeXShop / TeXworks**
1. Open `ieee_desk_object_integrity_paper_final.tex` in TeXShop or TeXworks
2. Set compiler to pdfLaTeX
3. Click Typeset/Compile

**Note:** PDF compilation not available in this environment. You must compile on your local machine.

---

## 4. Paper Structure

**Sections:**
1. Abstract
2. Index Terms
3. Introduction
4. Problem Definition and Scope
5. Related Work
6. System Architecture (with TikZ diagram)
7. Methodology (7 subsections)
8. Experimental Setup
9. Results and Analysis
10. Discussion
11. Limitations and Future Work
12. Conclusion
13. Acknowledgment
14. References

**Figures:**
- Figure 1: System architecture (TikZ diagram)
- Figure 2: Frame extraction
- Figure 3: YOLO detection results
- Figure 4: Tracking results
- Figure 5: Evidence frames (2 subfigures)
- Figure 6: Heatmaps (2 subfigures)

**Tables:**
- Table I: Unit Test Results
- Table II: Verified Project Results

**References:** 8 genuine academic citations

---

## 5. Verified Claims

All claims in the paper are supported by verified evidence:

| Claim | Evidence | Status |
|-------|----------|--------|
| 58/58 tests passed | Test logs rerun 2026-10-14 | ✅ Verified |
| YOLO: 0 detections on synthetic | milestone2_results.json | ✅ Verified |
| Tracking: 5 objects, 0 ID switches | milestone3_results.json | ✅ Verified |
| Events: 3 detected, P=1.0, R=1.0 | milestone5_results.json, milestone9_results.json | ✅ Verified |
| Baseline: 5 desk objects | milestone4_results.json | ✅ Verified |
| Heatmaps: 2250 object, 203 person | milestone7_results.json | ✅ Verified |

---

## 6. Changes Made

**Removed:**
- Internal JSON file citations (milestone2_results.json, etc.)
- Local file paths (data/raw/synthetic_desk_test.mp4, etc.)
- Placeholder architecture diagram references

**Added:**
- TikZ architecture diagram (Figure 1) based on actual project
- All 7 real project output images
- Professional figure captions
- Two properly formatted tables
- 8 genuine academic references

**Preserved:**
- All verified experimental results
- All limitations explicitly stated
- Synthetic data clearly distinguished from real data
- Event metrics limited to 3 scripted events
- No false positive claims beyond evidence

---

## 7. Architecture Diagram

**Created using TikZ** (embedded in LaTeX, Figure 1):
- Shows all 11 pipeline components
- Shows data flow between components
- Shows two operating modes (GT mode and YOLO mode)
- Professional IEEE-style block diagram
- No external image file needed

**Components shown:**
1. Video Input
2. Frame Extraction
3. YOLO Detection
4. GT Export
5. IoU Tracker
6. Desk ROI
7. Baseline Inventory
8. State Comparison
9. Event Generation
10. Person-Object Association
11. Spatial Heatmaps
12. Event Logs
13. Dashboard

---

## 8. Next Steps

1. **Edit authors:** Open `ieee_desk_object_integrity_paper_final.tex` and replace the placeholder author information (lines 15-27)
2. **Compile PDF:** Run pdflatex compilation commands on your local machine
3. **Review PDF:** Check all figures, tables, and formatting
4. **Adjust if needed:** Make any final adjustments to the LaTeX source
5. **Submit:** Submit the compiled PDF to your conference/journal

---

## 9. Compilation Troubleshooting

**If pdflatex is not found:**
- Install MiKTeX or TeX Live from their official websites
- Or use Overleaf (online LaTeX editor)

**If figures are not found:**
- Ensure all figure files are in the same directory as the .tex file
- Or adjust figure paths in the LaTeX source

**If bibliography has errors:**
- Run bibtex after the first pdflatex pass
- Run pdflatex two more times to resolve references

---

## 10. Summary

**Delivered:**
- Complete LaTeX source file with TikZ architecture diagram
- 7 figure files (real project outputs)
- Placeholder authors (ready for your editing)
- All internal references removed
- Professional IEEE formatting
- All verified results preserved
- All limitations explicitly stated

**Status:** Ready for author editing and PDF compilation on your local machine.

**Note:** PDF compilation was not possible in this environment due to missing pdflatex. You must compile on your local machine or use Overleaf.
