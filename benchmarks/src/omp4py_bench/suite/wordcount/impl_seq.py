"""Word count, sequential."""


def run(state: dict) -> dict:
    count = {}
    for line in state["lines"]:
        for word in line.split():
            if word in count:
                count[word] += 1
            else:
                count[word] = 1
    return count
