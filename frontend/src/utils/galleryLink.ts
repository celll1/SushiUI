/** A gallery row id: a positive safe integer, from a number or its decimal string. */
export function galleryIdOf(value: unknown): number | null {
  const parsed = typeof value === "string" && /^\d+$/.test(value.trim()) ? Number(value.trim()) : value;
  return typeof parsed === "number" && Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
}

/** The gallery row a generation response saved (`image.id`); null for skip_gallery, latent-only and training-preview results. */
export function resultGalleryId(result: unknown): number | null {
  const image = (result as { image?: { id?: unknown } } | null | undefined)?.image;
  return galleryIdOf(image?.id);
}

export const GALLERY_IMAGE_QUERY = "image";

/** Gallery page URL that opens the detail of `id`. */
export function galleryDetailHref(id: number): string {
  return `/gallery?${GALLERY_IMAGE_QUERY}=${id}`;
}
