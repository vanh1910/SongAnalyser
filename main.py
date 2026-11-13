from libManager.libManager import NavidromeClient

client = NavidromeClient()

try:
    client.test_connection()

    albums = client.get_all_albums()
    print(f"Found {len(albums)} albums")

    if albums:
        tracks = client.get_album_tracks(albums[0]["id"])

        if tracks:
            file_path = client.download_track(tracks[0])
            print(f"Downloaded: {file_path}")

            client.cleanup_temp_file(file_path)

finally:
    client.close()