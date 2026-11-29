#!/usr/bin/env python3
"""
Overlap Chunking Demo
Demonstrates the importance of overlap for context preservation
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

print("✂️ Overlap Chunking Demo")
print("=" * 50)

# Sample document with context that spans chunk boundaries
sample_document = """
TechCorp Equipment Reimbursement Policy

Section 1: Eligibility Requirements
Employees working from home may claim up to $500 per year for office equipment including desks, chairs, monitors, and computer accessories. This policy applies to full-time remote workers only. Part-time employees are not eligible for this benefit.

Section 2: Approval Process
All equipment purchases must be pre-approved by your direct manager. Submit a purchase request form at least 2 weeks before the intended purchase date. Include item description, estimated cost, and business justification. Manager approval is required before any purchase.

Section 3: Reimbursement Process
Receipts must be submitted within 30 days of purchase. Use the company expense reporting system to submit your claim. Include original receipts and manager approval email. Reimbursement will be processed within 2 weeks of submission.

Section 4: Equipment Standards
All equipment must meet company security standards. Computers must have approved antivirus software installed. Monitors must support minimum 1080p resolution. Chairs must be ergonomic and adjustable. Desks must provide adequate workspace for dual monitors.

Section 5: Return Policy
If employment ends within 12 months of purchase, equipment must be returned to the company. Equipment becomes employee property after 12 months of continuous employment. Returned equipment will be inspected for damage and normal wear.
"""

print("📄 Sample Document:")
print(f"Length: {len(sample_document)} characters")
print()

# Test 1: Chunking WITHOUT overlap
print("🔧 Test 1: Chunking WITHOUT Overlap")
print("-" * 40)

# Note on separators: we deliberately leave "\n\n" and "\n" out of the list.
# Paragraph breaks are already natural boundaries, so if the splitter is allowed
# to use them it lands on clean breaks and the overlap never actually engages -
# which hides the very effect this demo exists to show. Splitting on spaces
# forces the boundaries to fall mid-paragraph, where overlap matters.
splitter_no_overlap = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0,  # No overlap
    separators=[" ", ""]
)

chunks_no_overlap = splitter_no_overlap.split_text(sample_document)

def show_boundaries(chunks):
    """Show the start AND end of each chunk.

    Overlap lives at the boundaries, so a leading preview alone hides the very
    thing this demo is about.
    """
    for i, chunk in enumerate(chunks, 1):
        text = chunk.strip()
        print(f"Chunk {i} ({len(chunk)} chars)")
        print(f"  starts: {text[:70]}...")
        print(f"  ends:   ...{text[-70:]}")
    print()


def shared_text(previous, following):
    """Return the longest suffix of `previous` that prefixes `following`."""
    limit = min(len(previous), len(following))
    for size in range(limit, 0, -1):
        if previous[-size:] == following[:size]:
            return previous[-size:]
    return ""


print(f"Created {len(chunks_no_overlap)} chunks without overlap:")
show_boundaries(chunks_no_overlap)

# Test 2: Chunking WITH overlap
print("🔧 Test 2: Chunking WITH Overlap")
print("-" * 40)

splitter_with_overlap = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,  # 50 character overlap
    separators=[" ", ""]  # same separators as above - only the overlap differs
)

chunks_with_overlap = splitter_with_overlap.split_text(sample_document)

print(f"Created {len(chunks_with_overlap)} chunks with overlap:")
show_boundaries(chunks_with_overlap)

# Show the difference using the text actually produced above, so the analysis
# always matches what the user just saw.
print("🔍 Overlap Analysis:")
print(f"Without overlap ({len(chunks_no_overlap)} chunks) - text shared between neighbours:")
for i in range(len(chunks_no_overlap) - 1):
    overlap = shared_text(chunks_no_overlap[i], chunks_no_overlap[i + 1])
    if overlap:
        print(f"  Chunk {i + 1} -> {i + 2}: {len(overlap)} chars shared")
    else:
        print(f"  Chunk {i + 1} -> {i + 2}: ❌ nothing shared - context is lost at this boundary")
print()

print(f"With overlap ({len(chunks_with_overlap)} chunks) - text shared between neighbours:")
for i in range(len(chunks_with_overlap) - 1):
    overlap = shared_text(chunks_with_overlap[i], chunks_with_overlap[i + 1])
    if overlap:
        print(f"  Chunk {i + 1} -> {i + 2}: ✅ {len(overlap)} chars shared: {overlap.strip()[:70]!r}")
    else:
        print(f"  Chunk {i + 1} -> {i + 2}: no shared text (separator fell on a clean break)")
print()

print("💡 Overlap Benefits:")
print("✅ Preserves context across chunk boundaries")
print("✅ Prevents loss of important information")
print("✅ Improves search accuracy")
print("✅ Better semantic understanding")
print("✅ Reduces false negatives in search")

# Create completion marker
with open("overlap_chunking_complete.txt", "w") as f:
    f.write("Overlap chunking demo completed successfully")

print("\n✅ Overlap chunking demo completed!")
