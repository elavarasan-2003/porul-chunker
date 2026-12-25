namespace PorulChunker.Core;

/// <summary>
/// Structural block types extracted into the document intermediate representation.
/// </summary>
public enum BlockType
{
    /// <summary>Section heading.</summary>
    Heading,

    /// <summary>Standard prose paragraph.</summary>
    Paragraph,

    /// <summary>List item or list block.</summary>
    ListItem,

    /// <summary>Fenced or indented code block.</summary>
    Code,

    /// <summary>Markdown or structured table.</summary>
    Table,

    /// <summary>Blockquote text.</summary>
    Quote,

    /// <summary>Image or figure placeholder.</summary>
    Image
}
