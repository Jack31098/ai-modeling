# English calibration and evaluation selections

These experiments use 1,152-byte windows from 26 English texts in the GITenberg mirrors of Project Gutenberg. The catalogue pages below identify the works as public domain in the USA. See the [Project Gutenberg licence](https://www.gutenberg.org/policy/license.html) and each source's notice. This repository does not include any book text or sampled passages. Source names identify provenance and do not imply endorsement.

[sources.json](sources.json) pins each Git blob, its source repository, offsets and split. The earlier local Alice file was left out. The source loader takes the body between the Gutenberg start and end markers, collapses ASCII whitespace, trims the result and encodes it as UTF-8. Windows start after the first space following evenly spaced bin midpoints in the central 80% of each body. This byte model can accept a split UTF-8 character at the right boundary. The local cache contains 534,528 selected bytes. The corpus SHA-256 is `ec6664dd6f6553b390a48a683952482ac9b9169027b69a2da2ba9e9211cdb518`.

| Split | Catalogue | GITenberg mirror | Windows |
|---|---|---|---:|
| train | [Pride and Prejudice by Jane Austen](https://www.gutenberg.org/ebooks/1342) | [1342-0.txt](https://github.com/GITenberg/Pride-and-Prejudice_1342) | 24 |
| train | [A Tale of Two Cities by Charles Dickens](https://www.gutenberg.org/ebooks/98) | [98-0.txt](https://github.com/GITenberg/A-Tale-of-Two-Cities_98) | 24 |
| train | [Adventures of Huckleberry Finn by Mark Twain](https://www.gutenberg.org/ebooks/76) | [76-0.txt](https://github.com/GITenberg/Adventures-of-Huckleberry-Finn_76) | 24 |
| train | [The Adventures of Sherlock Holmes by Arthur Conan Doyle](https://www.gutenberg.org/ebooks/1661) | [1661.txt](https://github.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661) | 24 |
| train | [The Time Machine by H. G. Wells](https://www.gutenberg.org/ebooks/35) | [35-0.txt](https://github.com/GITenberg/The-Time-Machine_35) | 24 |
| train | [Treasure Island by Robert Louis Stevenson](https://www.gutenberg.org/ebooks/120) | [120-0.txt](https://github.com/GITenberg/Treasure-Island_120) | 24 |
| train | [The Picture of Dorian Gray by Oscar Wilde](https://www.gutenberg.org/ebooks/174) | [174.txt](https://github.com/GITenberg/The-Picture-of-Dorian-Gray_174) | 24 |
| train | [Persuasion by Jane Austen](https://www.gutenberg.org/ebooks/105) | [105.txt](https://github.com/GITenberg/Persuasion_105) | 24 |
| train | [Great Expectations by Charles Dickens](https://www.gutenberg.org/ebooks/1400) | [1400-0.txt](https://github.com/GITenberg/Great-Expectations_1400) | 24 |
| train | [The Adventures of Tom Sawyer, Complete by Mark Twain](https://www.gutenberg.org/ebooks/74) | [74-0.txt](https://github.com/GITenberg/The-Adventures-of-Tom-Sawyer_74) | 24 |
| train | [A Study in Scarlet by Arthur Conan Doyle](https://www.gutenberg.org/ebooks/244) | [244-0.txt](https://github.com/GITenberg/A-Study-in-Scarlet_244) | 24 |
| train | [The war of the worlds by H. G. Wells](https://www.gutenberg.org/ebooks/36) | [36-0.txt](https://github.com/GITenberg/The-War-of-the-Worlds_36) | 24 |
| train | [The Prince by Niccolò Machiavelli](https://www.gutenberg.org/ebooks/1232) | [1232.txt](https://github.com/GITenberg/The-Prince_1232) | 24 |
| train | [Wuthering Heights by Emily Brontë](https://www.gutenberg.org/ebooks/768) | [768.txt](https://github.com/GITenberg/Wuthering-Heights_768) | 24 |
| train | [Little Women by Louisa May Alcott](https://www.gutenberg.org/ebooks/514) | [514.txt](https://github.com/GITenberg/Little-Women_514) | 24 |
| train | [Walden, and On The Duty Of Civil Disobedience by Henry David Thoreau](https://www.gutenberg.org/ebooks/205) | [205-0.txt](https://github.com/GITenberg/Walden-and-On-The-Duty-Of-Civil-Disobedience_205) | 24 |
| val | [Peter Pan : [Peter and Wendy] by J. M. Barrie](https://www.gutenberg.org/ebooks/16) | [16-0.txt](https://github.com/GITenberg/Peter-Pan_16) | 8 |
| val | [The call of the wild by Jack London](https://www.gutenberg.org/ebooks/215) | [215-0.txt](https://github.com/GITenberg/The-Call-of-the-Wild_215) | 8 |
| val | [Anne of Green Gables by L. M. Montgomery](https://www.gutenberg.org/ebooks/45) | [45-0.txt](https://github.com/GITenberg/Anne-of-Green-Gables_45) | 8 |
| val | [The Awakening, and Selected Short Stories by Kate Chopin](https://www.gutenberg.org/ebooks/160) | [160-0.txt](https://github.com/GITenberg/The-Awakening-and-Selected-Short-Stories_160) | 8 |
| test | [The Wonderful Wizard of Oz by L. Frank Baum](https://www.gutenberg.org/ebooks/55) | [55.txt](https://github.com/GITenberg/The-Wonderful-Wizard-of-Oz_55) | 8 |
| test | [Dracula by Bram Stoker](https://www.gutenberg.org/ebooks/345) | [345.txt](https://github.com/GITenberg/Dracula_345) | 8 |
| test | [The Turn of the Screw by Henry James](https://www.gutenberg.org/ebooks/209) | [209-0.txt](https://github.com/GITenberg/The-Turn-of-the-Screw_209) | 8 |
| test | [The Secret Garden by Frances Hodgson Burnett](https://www.gutenberg.org/ebooks/113) | [113-0.txt](https://github.com/GITenberg/The-Secret-Garden_113) | 8 |
| test | [The Jungle Book by Rudyard Kipling](https://www.gutenberg.org/ebooks/236) | [236-0.txt](https://github.com/GITenberg/The-Jungle-Book_236) | 8 |
| test | [Autobiography of Benjamin Franklin by Benjamin Franklin](https://www.gutenberg.org/ebooks/20203) | [20203.txt](https://github.com/GITenberg/Autobiography-of-Benjamin-Franklin_20203) | 8 |

The author partition is disjoint. The script checks the sampled bytes for identical windows and cross-split overlaps of at least 128 bytes. It does not test semantic similarity or H-Net pretraining overlap. Book-level replication is limited, especially for validation (four books) and testing (six books). These selections mainly represent historical prose.
