# Design suggestions: Lucy

| | A. Day planner | B. Command desk | C. Sky |
|---|---|---|---|
| Mock-up | [mockup-a.png](mockup-a.png) | [mockup-b.png](mockup-b.png) | [mockup-c.png](mockup-c.png) |
| First thing you see | Your tasks | The conversation | Lucy's sentence |
| Strong point | Tasks, calendar and Lucy at the same time | Fast with the keyboard | The most personality |
| Weak point | The least surprising look | Keys do not help on a phone | A full day does not fit on the arc, and the conversation needs a page of its own |
| Drawn from | R1, R2, R3, R5, R8, R12 | R4, R6, R8 | R5, R7, R9, R10, R11 |

## Chosen and built on 2026-12-23: A, Day planner
You see your free time while you talk to Lucy, and a full day still fits. C is the better choice if
character matters more to you than space.

## Flow and navigation
- Today is the first page, not an empty chat. [R1, R2, R7]
- The chat stays open beside the day. [R1, R12]
- On a phone: three tabs at the bottom, and the text field is always there. [R12]

## Layout and hierarchy
- Late tasks first, then today, then later. [R1, R2]
- One main thing for each column, separated by space and one thin line. [R2]

## Key components
- Events in soft colours with dark text. [R1, R3]
- The approval is a small form, one line for each value, with Approve, Change and Don't do it. [R5, R8]

## Visual style (direction A)
- Colours: page #FFFFFF, side #F3F4F7, text #20242C, action #2A66DF (#2F6FED in the mock-up), late #D8414E.
- Contrast of text: main 15.6, grey 5.0, button 5.1, late text (#B4232F) 6.5. The minimum is 4.5.
- Type: Segoe UI Variable: 13 small, 14.5 buttons, 16 text, 20 name, 27 title. The mock-ups are drawn smaller than real size. On a phone or Mac the page needs a font file of its own, or that system's font.
- Spacing: 4, 8, 12, 16, 24, 32 in the build (the mock-up is not exact). Corners: 8 for events, 12 for cards.
- Dark version: built, see `src/lucy/web/app.css`.

## Interaction and motion
- No animation without an action from you. The approval changes into its result in the same place. [R8]

## Accessibility
- Late is a word and a colour, never only a colour.
- The focus stays in the text field when an approval arrives, so Enter cannot approve it. [R8]

## Avoid
- A robot or mascot. It takes the place of your day. [R11, R12]
- Number boxes such as "25 emails scanned". They do not help you to decide anything. [R12]

## Technique
The page can stay plain HTML, CSS and JavaScript. None of the three needs a framework.
