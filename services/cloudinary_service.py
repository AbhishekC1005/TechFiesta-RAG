import cloudinary
import cloudinary.uploader
import cloudinary.api
from config import get_settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CloudinaryService:
    """Service for handling Cloudinary file uploads and management."""

    def __init__(self):
        """Initialize Cloudinary configuration."""
        settings = get_settings()
        cloudinary.config(
            cloud_name=settings.CLOUDINARY_CLOUD_NAME,
            api_key=settings.CLOUDINARY_API_KEY,
            api_secret=settings.CLOUDINARY_API_SECRET,
            secure=True
        )
        logger.info("Cloudinary configured successfully")

    def upload_file(self, file_bytes: bytes, filename: str, folder: str = "rag_documents") -> dict:
        """
        Upload a file to Cloudinary.

        Args:
            file_bytes: File content in bytes
            filename: Original filename
            folder: Cloudinary folder to store the file

        Returns:
            Dictionary containing upload result with secure_url, public_id, etc.
        """
        try:
            logger.info(f"Uploading file: {filename} to Cloudinary")

            # Determine resource type based on file extension
            resource_type = self._get_resource_type(filename)

            # Upload to Cloudinary
            import re
            clean_filename = re.sub(r'[^a-zA-Z0-9]', '_', filename.split('.')[0])
            public_id = f"{folder}/{clean_filename}_{self._generate_timestamp()}"

            upload_result = cloudinary.uploader.upload(
                file_bytes,
                folder=folder,
                public_id=public_id,
                resource_type=resource_type,
                overwrite=True
            )

            logger.info(f"File uploaded successfully: {upload_result['secure_url']}")
            return {
                "success": True,
                "url": upload_result["secure_url"],
                "public_id": upload_result["public_id"],
                "resource_type": resource_type,
                "format": upload_result.get("format"),
                "bytes": upload_result.get("bytes"),
                "filename": filename
            }

        except Exception as e:
            logger.error(f"Error uploading to Cloudinary: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def delete_file(self, public_id: str, resource_type: str = "auto") -> bool:
        """
        Delete a file from Cloudinary.

        Args:
            public_id: Cloudinary public ID of the file
            resource_type: Type of resource (image, raw, video, auto)

        Returns:
            True if deletion was successful, False otherwise
        """
        try:
            logger.info(f"Deleting file from Cloudinary: {public_id}")
            result = cloudinary.uploader.destroy(public_id, resource_type=resource_type)

            if result.get("result") == "ok":
                logger.info("File deleted successfully from Cloudinary")
                return True
            else:
                logger.warning(f"Cloudinary deletion result: {result}")
                return False

        except Exception as e:
            logger.error(f"Error deleting from Cloudinary: {e}")
            return False

    def get_file_info(self, public_id: str) -> dict:
        """
        Get information about a file from Cloudinary.

        Args:
            public_id: Cloudinary public ID

        Returns:
            Dictionary with file information
        """
        try:
            result = cloudinary.api.resource(public_id)
            return {
                "success": True,
                "info": result
            }
        except Exception as e:
            logger.error(f"Error getting file info: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def download_file(self, url: str) -> bytes:
        """
        Download a file from a URL.

        Args:
            url: File URL (typically Cloudinary URL)

        Returns:
            File content in bytes
        """
        import requests

        try:
            logger.info(f"Downloading file from: {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response.content
        except Exception as e:
            logger.error(f"Error downloading file: {e}")
            raise

    def _get_resource_type(self, filename: str) -> str:
        """Determine Cloudinary resource type based on file extension."""
        extension = filename.lower().split('.')[-1] if '.' in filename else ''

        image_extensions = {'jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'svg'}
        video_extensions = {'mp4', 'avi', 'mov', 'wmv', 'flv', 'mkv'}
        raw_extensions = {'pdf', 'doc', 'docx', 'txt', 'zip', 'json'}

        if extension in image_extensions:
            return "image"
        elif extension in video_extensions:
            return "video"
        elif extension in raw_extensions:
            return "raw"
        else:
            return "auto"

    def _generate_timestamp(self) -> str:
        """Generate a timestamp string for unique public IDs."""
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")
